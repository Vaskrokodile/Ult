import { useEffect, useMemo, useState } from 'react';
import { Check, ChevronDown, ChevronRight, Wrench } from 'lucide-react';
import type { WorkspaceToolCallDTO } from '../types';

interface ReasoningOrbProps {
  isThinking: boolean;
  thought?: string;
  toolCalls?: WorkspaceToolCallDTO[];
  modelId?: string;
  tps?: number;
  startedAt: number;
}

interface BreakdownStep {
  id: string;
  kind: 'thought' | 'tool';
  label: string;
  detail: string;
  ok?: boolean;
}

/**
 * Animated Model Reasoning Orb + structured step-by-step breakdown card.
 * Shows live orbiting sapphire-indigo core while reasoning and collapses cleanly when done.
 */
export function ReasoningOrb({
  isThinking,
  thought = '',
  toolCalls = [],
  modelId,
  tps,
  startedAt,
}: ReasoningOrbProps) {
  const [expanded, setExpanded] = useState(isThinking);
  const [elapsedMs, setElapsedMs] = useState(0);

  useEffect(() => {
    if (!isThinking) return;
    setExpanded(true);
    const id = window.setInterval(() => {
      setElapsedMs(Math.max(0, Date.now() - startedAt));
    }, 100);
    return () => window.clearInterval(id);
  }, [isThinking, startedAt]);

  const steps = useMemo<BreakdownStep[]>(() => {
    const out: BreakdownStep[] = [];
    const chunks = thought
      .split(/\n{2,}/)
      .map((s) => s.trim())
      .filter(Boolean);

    chunks.forEach((chunk, idx) => {
      const firstLine = chunk.split('\n')[0].replace(/^[-*•\d.)\s]+/, '').trim();
      out.push({
        id: `th-${idx}`,
        kind: 'thought',
        label: firstLine.slice(0, 84) || `Reasoning step ${idx + 1}`,
        detail: chunk,
      });
    });

    toolCalls.forEach((tc, idx) => {
      const argPreview = Object.values(tc.args || {})[0];
      out.push({
        id: `tc-${idx}`,
        kind: 'tool',
        label: `${tc.tool}${argPreview ? ` · ${String(argPreview).slice(0, 48)}` : ''}`,
        detail: tc.result,
        ok: tc.ok,
      });
    });

    return out;
  }, [thought, toolCalls]);

  const secondsText = (Math.max(elapsedMs, 100) / 1000).toFixed(1);
  const stepCount = steps.length;

  return (
    <div className={`t3-orb-card ${isThinking ? 'thinking' : ''}`}>
      <button
        type="button"
        className="t3-orb-header"
        onClick={() => setExpanded((v) => !v)}
        aria-expanded={expanded}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, minWidth: 0 }}>
          {/* Animated Orbital Reasoning Orb */}
          <span className={`t3-orb ${isThinking ? 'active' : 'done'}`} aria-hidden="true">
            <span className="t3-orb-ring outer" />
            <span className="t3-orb-ring inner" />
            <span className="t3-orb-core" />
          </span>

          <span style={{ fontWeight: 550, fontSize: 12.5, color: 'var(--fg)' }}>
            {isThinking
              ? `Reasoning${modelId ? ` · ${modelId}` : ''}`
              : `Reasoned${stepCount > 0 ? ` · ${stepCount} step${stepCount === 1 ? '' : 's'}` : ''}`}
          </span>

          <span style={{ fontSize: 11, fontFamily: 'var(--font-mono)', color: 'var(--fg-muted)' }}>
            {isThinking ? `${secondsText}s` : tps ? `${tps} tok/s` : 'complete'}
          </span>
        </div>

        <span style={{ color: 'var(--fg-muted)', display: 'inline-flex', alignItems: 'center' }}>
          {expanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
        </span>
      </button>

      {expanded && (
        <div className="t3-orb-body">
          {steps.length === 0 ? (
            <div style={{ fontSize: 12, fontFamily: 'var(--font-mono)', color: 'var(--fg-muted)', padding: '2px 0' }}>
              {isThinking ? 'Initializing reasoning trace and inspecting context...' : 'Completed reasoning.'}
            </div>
          ) : (
            <ol className="t3-orb-steps">
              {steps.map((st, idx) => (
                <li key={st.id} className="t3-orb-step">
                  <span className={`t3-orb-step-node ${st.kind === 'tool' ? (st.ok ? 'ok' : 'err') : ''}`}>
                    {st.kind === 'tool' ? <Wrench size={9} /> : !isThinking && idx < steps.length ? <Check size={9} /> : idx + 1}
                  </span>
                  <div style={{ flex: 1, minWidth: 0 }}>
                    <div style={{ fontSize: 12, fontWeight: 500, color: 'var(--fg-soft)' }}>{st.label}</div>
                    {st.detail !== st.label && (
                      <pre className="t3-orb-detail">{st.detail}</pre>
                    )}
                  </div>
                </li>
              ))}
            </ol>
          )}
        </div>
      )}
    </div>
  );
}
