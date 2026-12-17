import { useMemo, useState } from 'react';
import {
  CheckCircle2,
  Circle,
  Hash,
  MessageSquare,
  Network,
  Send,
  Square,
  Wrench,
  Zap,
} from 'lucide-react';
import { ultApi } from '../lib/api';
import type { OrchestratorStatusDTO } from '../types';
import { RichMarkdown } from './RichMarkdown';

interface OrchestratorPanelProps {
  status: OrchestratorStatusDTO;
  onStopGoal: () => Promise<void>;
  onToast: (msg: string) => void;
}

const CHANNELS = ['#all', '#decisions', '#reviews', '#dm'] as const;

export function OrchestratorPanel({ status, onStopGoal, onToast }: OrchestratorPanelProps) {
  const [activeChannel, setActiveChannel] = useState<string>('#all');
  const [selectedAgent, setSelectedAgent] = useState<string | null>(null);
  const [composer, setComposer] = useState('');
  const [sending, setSending] = useState(false);

  const session = status.session;

  const filteredMessages = useMemo(() => {
    if (!session) return [];
    if (activeChannel === '#all') return session.messages;
    return session.messages.filter((m) => m.channel === activeChannel);
  }, [session, activeChannel]);

  const activeSubagent = useMemo(() => {
    if (!session || !selectedAgent) return null;
    return session.subagents.find((s) => s.handle === selectedAgent) ?? null;
  }, [session, selectedAgent]);

  const handleSendHumanMessage = async (e: React.FormEvent) => {
    e.preventDefault();
    const text = composer.trim();
    if (!text || !session || sending) return;
    setSending(true);
    try {
      const res = await ultApi.postOrchestratorMessage({
        content: text,
        channel: activeChannel,
      });
      if (res.ok) {
        setComposer('');
      } else {
        onToast(res.error || 'Failed to post to Message Board');
      }
    } finally {
      setSending(false);
    }
  };

  return (
    <aside className="ult-orch-pane" aria-label="Live Orchestrator and Shared Message Board">
      {/* Goal Loop HUD Strip */}
      <div className="ult-orch-hud">
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, minWidth: 0 }}>
          <Network size={14} style={{ color: 'var(--indigo-400)', flexShrink: 0 }} />
          <span style={{ fontWeight: 600, fontSize: 13 }}>Orchestrator Swarm</span>
          <span className="ult-pill green">/goal ACTIVE</span>
          {session && (
            <span className="ult-pill indigo">
              Round {session.current_round}/{session.max_rounds} · {session.status.toUpperCase()}
            </span>
          )}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          {session && (
            <span className="ult-pill" style={{ fontFamily: 'var(--font-mono)' }}>
              <Zap size={11} style={{ color: '#79E6A9' }} />
              <span>{session.aggregate_tps.toFixed(1)} tok/s</span>
            </span>
          )}
          {session && ['planning', 'running', 'verifying'].includes(session.status) && (
            <button type="button" className="ult-btn ult-btn-danger" style={{ height: 26 }} onClick={onStopGoal}>
              <Square size={11} />
              <span>Stop Goal</span>
            </button>
          )}
        </div>
      </div>

      {/* Acceptance Criteria Strip */}
      {session && session.acceptance_criteria.length > 0 && (
        <div
          style={{
            padding: '8px 14px',
            borderBottom: '1px solid var(--b-border)',
            display: 'flex',
            flexWrap: 'wrap',
            gap: 8,
            background: 'rgba(10, 10, 14, 0.9)',
          }}
        >
          {session.acceptance_criteria.map((c, idx) => (
            <span key={idx} className={`ult-pill ${c.met ? 'green' : ''}`} style={{ fontSize: 11 }}>
              {c.met ? <CheckCircle2 size={11} /> : <Circle size={10} />}
              <span>{c.text}</span>
            </span>
          ))}
        </div>
      )}

      {!session ? (
        <div
          style={{
            flex: 1,
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            padding: 28,
            textAlign: 'center',
            gap: 10,
          }}
        >
          <MessageSquare size={26} style={{ color: 'var(--indigo-400)', opacity: 0.85 }} />
          <div style={{ fontWeight: 600, fontSize: 14 }}>Shared Message Board Ready</div>
          <p className="ult-muted" style={{ maxWidth: 380 }}>
            Send any objective in the Workspace chat. The Lead Coordinator will decompose it into a task DAG, spawn
            parallel subagents, and stream their live collaboration here while <code>/goal</code> verifies completion.
          </p>
        </div>
      ) : (
        <div className="ult-orch-body">
          {/* Left Rail: Live Subagent Roster */}
          <div className="ult-orch-roster">
            <button
              type="button"
              className={`ult-agent-card ${selectedAgent === null ? 'active' : ''}`}
              onClick={() => setSelectedAgent(null)}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span style={{ fontWeight: 600, fontSize: 12.5 }}>Shared Board</span>
                <span className="ult-pill" style={{ fontSize: 10 }}>{session.messages.length}</span>
              </div>
              <span className="ult-muted" style={{ fontSize: 11 }}>All inter-agent messages</span>
            </button>

            <div className="ult-stat-label" style={{ marginTop: 6, paddingLeft: 2 }}>
              Subagents ({session.subagents.length})
            </div>

            {session.subagents.map((sub) => {
              const dotColor =
                sub.status === 'done'
                  ? '#2CC873'
                  : sub.status === 'failed'
                    ? '#E05A4F'
                    : sub.status === 'working' || sub.status === 'thinking'
                      ? '#3B66F5'
                      : '#6B7280';
              return (
                <button
                  key={sub.handle}
                  type="button"
                  className={`ult-agent-card ${selectedAgent === sub.handle ? 'active' : ''}`}
                  onClick={() => setSelectedAgent(sub.handle)}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6 }}>
                    <span style={{ fontWeight: 600, fontSize: 12, fontFamily: 'var(--font-mono)' }}>
                      {sub.handle}
                    </span>
                    <span
                      style={{
                        width: 7,
                        height: 7,
                        borderRadius: 999,
                        background: dotColor,
                        flexShrink: 0,
                      }}
                    />
                  </div>
                  <div className="ult-muted" style={{ fontSize: 11 }}>
                    {sub.role} · {sub.model_id}
                  </div>
                  <div
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      fontSize: 10.5,
                      fontFamily: 'var(--font-mono)',
                      color: 'var(--b-text-muted)',
                    }}
                  >
                    <span>{sub.status}</span>
                    <span>{sub.tps > 0 ? `${sub.tps} tok/s` : `${sub.tool_calls.length} tools`}</span>
                  </div>
                </button>
              );
            })}
          </div>

          {/* Right Area: Shared Message Board OR Selected Subagent Inspector */}
          {activeSubagent ? (
            <div className="ult-orch-board" style={{ padding: 14, overflowY: 'auto', gap: 12 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <div>
                  <div style={{ fontWeight: 600, fontSize: 14, fontFamily: 'var(--font-mono)' }}>
                    {activeSubagent.handle} · {activeSubagent.role}
                  </div>
                  <div className="ult-muted" style={{ fontSize: 11.5 }}>
                    Model: {activeSubagent.model_id} · Reasoning: {activeSubagent.reasoning_level} · Context:{' '}
                    {activeSubagent.context_tokens.toLocaleString()} / {activeSubagent.max_context.toLocaleString()}
                  </div>
                </div>
                <button type="button" className="ult-btn" onClick={() => setSelectedAgent(null)}>
                  Back to Board
                </button>
              </div>

              {activeSubagent.live_thought && (
                <div className="ult-think-box">
                  <strong>Thinking:</strong>
                  {'\n'}
                  {activeSubagent.live_thought}
                </div>
              )}

              {activeSubagent.live_output && (
                <div className="ult-card" style={{ padding: 12 }}>
                  <div className="ult-stat-label" style={{ marginBottom: 6 }}>Live Output</div>
                  <RichMarkdown content={activeSubagent.live_output} />
                </div>
              )}

              {activeSubagent.tool_calls.length > 0 && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                  <div className="ult-stat-label">Executed Tool Calls ({activeSubagent.tool_calls.length})</div>
                  {activeSubagent.tool_calls.map((tc) => (
                    <div key={tc.id} className="ult-board-msg">
                      <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12, fontFamily: 'var(--font-mono)' }}>
                        <Wrench size={12} style={{ color: 'var(--indigo-400)' }} />
                        <strong>{tc.tool}</strong>
                        <span className={`ult-pill ${tc.ok ? 'green' : 'red'}`}>{tc.ok ? 'OK' : 'ERR'}</span>
                      </div>
                      <pre className="ult-log-box" style={{ maxHeight: 110, margin: 0 }}>
                        {tc.result}
                      </pre>
                    </div>
                  ))}
                </div>
              )}
            </div>
          ) : (
            <div className="ult-orch-board">
              <div className="ult-channel-tabs">
                {CHANNELS.map((ch) => (
                  <button
                    key={ch}
                    type="button"
                    className={`board-subview-btn ${activeChannel === ch ? 'active' : ''}`}
                    onClick={() => setActiveChannel(ch)}
                  >
                    <Hash size={11} style={{ marginRight: 3 }} />
                    <span>{ch.slice(1)}</span>
                  </button>
                ))}
              </div>

              <div className="ult-board-feed">
                {filteredMessages.length === 0 ? (
                  <div className="ult-muted" style={{ padding: 12 }}>
                    No messages in {activeChannel} yet.
                  </div>
                ) : (
                  filteredMessages.map((msg) => (
                    <div
                      key={msg.id}
                      className={`ult-board-msg ${
                        msg.kind === 'human' ? 'is-human' : msg.kind === 'goal_check' ? 'is-goal' : ''
                      }`}
                    >
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6 }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                          <span style={{ fontWeight: 600, fontSize: 12, fontFamily: 'var(--font-mono)', color: 'var(--indigo-300)' }}>
                            {msg.sender}
                          </span>
                          <span className="ult-muted" style={{ fontSize: 11 }}>{msg.sender_role}</span>
                          <span className="ult-pill" style={{ fontSize: 10 }}>{msg.channel}</span>
                          {msg.to_handle && (
                            <span className="ult-pill indigo" style={{ fontSize: 10 }}>→ {msg.to_handle}</span>
                          )}
                        </div>
                        <span className="ult-muted" style={{ fontSize: 10.5, fontFamily: 'var(--font-mono)' }}>
                          {new Date(msg.timestamp).toLocaleTimeString()}
                        </span>
                      </div>
                      <div style={{ fontSize: 12.5 }}>
                        <RichMarkdown content={msg.content} />
                      </div>
                    </div>
                  ))
                )}
              </div>

              <form className="ult-board-composer" onSubmit={handleSendHumanMessage}>
                <input
                  className="ult-input"
                  style={{ flex: 1 }}
                  value={composer}
                  onChange={(e) => setComposer(e.target.value)}
                  placeholder={`Message ${activeChannel} (use @agent or @all to wake peers)...`}
                />
                <button type="submit" className="ult-btn ult-btn-primary" disabled={sending || !composer.trim()}>
                  <Send size={12} />
                  <span>Send</span>
                </button>
              </form>
            </div>
          )}
        </div>
      )}
    </aside>
  );
}
