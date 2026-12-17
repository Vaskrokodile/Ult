import { useEffect, useMemo, useState } from 'react';
import {
  CheckCircle2,
  ChevronLeft,
  Circle,
  FileCode2,
  Folder,
  Hash,
  MessageSquare,
  Send,
  Square,
  Wrench,
  X,
  Zap,
} from 'lucide-react';
import { ultApi } from '../lib/api';
import type { OrchestratorStatusDTO } from '../types';
import { RichMarkdown } from './RichMarkdown';

interface T3RightPanelProps {
  tab: 'orchestrator' | 'files';
  onTabChange: (tab: 'orchestrator' | 'files') => void;
  onClose: () => void;
  orchestrator: OrchestratorStatusDTO;
  onStopGoal: () => Promise<void>;
  onToast: (msg: string) => void;
}

const CHANNELS = ['#all', '#decisions', '#reviews', '#dm'] as const;

export function T3RightPanel({
  tab,
  onTabChange,
  onClose,
  orchestrator,
  onStopGoal,
  onToast,
}: T3RightPanelProps) {
  // Files state
  const [cwdPath, setCwdPath] = useState('.');
  const [entries, setEntries] = useState<Array<{ name: string; is_dir: boolean; path: string }>>([]);
  const [preview, setPreview] = useState<{ path: string; content: string } | null>(null);

  // Orchestrator state
  const [channel, setChannel] = useState<string>('#all');
  const [selectedAgent, setSelectedAgent] = useState<string | null>(null);
  const [msgText, setMsgText] = useState('');
  const [sending, setSending] = useState(false);

  useEffect(() => {
    if (tab !== 'files') return;
    ultApi
      .listFiles(cwdPath)
      .then((res) => setEntries(res.entries))
      .catch(() => {});
  }, [tab, cwdPath]);

  const session = orchestrator.session;

  const filteredMessages = useMemo(() => {
    if (!session) return [];
    if (channel === '#all') return session.messages;
    return session.messages.filter((m) => m.channel === channel);
  }, [session, channel]);

  const activeSubagent = useMemo(() => {
    if (!session || !selectedAgent) return null;
    return session.subagents.find((s) => s.handle === selectedAgent) ?? null;
  }, [session, selectedAgent]);

  const sendBoardMessage = async (e: React.FormEvent) => {
    e.preventDefault();
    const text = msgText.trim();
    if (!text || !session || sending) return;
    setSending(true);
    try {
      const res = await ultApi.postOrchestratorMessage({ content: text, channel });
      if (res.ok) setMsgText('');
      else onToast(res.error || 'Failed to post');
    } finally {
      setSending(false);
    }
  };

  return (
    <aside className="t3-right-panel" aria-label="Right inspector panel">
      <div className="t3-right-header">
        <div className="t3-seg">
          <button
            type="button"
            className={`t3-seg-btn ${tab === 'orchestrator' ? 'active' : ''}`}
            onClick={() => onTabChange('orchestrator')}
          >
            Orchestrator
          </button>
          <button
            type="button"
            className={`t3-seg-btn ${tab === 'files' ? 'active' : ''}`}
            onClick={() => onTabChange('files')}
          >
            Files
          </button>
        </div>

        <button type="button" className="t3-icon-btn" onClick={onClose} aria-label="Close panel">
          <X size={14} />
        </button>
      </div>

      {tab === 'files' ? (
        <div style={{ flex: 1, minHeight: 0, display: 'flex', flexDirection: 'column' }}>
          <div
            style={{
              padding: '8px 12px',
              borderBottom: '1px solid var(--border)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              fontSize: 11.5,
              fontFamily: 'var(--font-mono)',
              color: 'var(--fg-muted)',
            }}
          >
            <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{cwdPath}</span>
            {cwdPath !== '.' && (
              <button
                type="button"
                className="t3-btn"
                style={{ height: 24, padding: '0 8px', fontSize: 11 }}
                onClick={() => {
                  const parts = cwdPath.split('/').filter(Boolean);
                  parts.pop();
                  setCwdPath(parts.length ? parts.join('/') : '.');
                }}
              >
                <ChevronLeft size={12} />
                <span>Up</span>
              </button>
            )}
          </div>

          <div style={{ flex: 1, overflowY: 'auto', padding: 8, display: 'flex', flexDirection: 'column', gap: 2 }}>
            {entries.map((ent) => (
              <button
                key={ent.path}
                type="button"
                className="t3-thread-row"
                style={{ fontFamily: 'var(--font-mono)', fontSize: 12 }}
                onClick={async () => {
                  if (ent.is_dir) {
                    setCwdPath(ent.path);
                  } else {
                    try {
                      const r = await ultApi.readFile(ent.path);
                      setPreview({ path: r.path, content: r.content });
                    } catch (e) {
                      onToast(String(e));
                    }
                  }
                }}
              >
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 7, minWidth: 0 }}>
                  {ent.is_dir ? <Folder size={13} /> : <FileCode2 size={13} style={{ color: 'var(--fg-muted)' }} />}
                  <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{ent.name}</span>
                </span>
              </button>
            ))}
          </div>

          {preview && (
            <div style={{ borderTop: '1px solid var(--border)', padding: 10, maxHeight: '48%', display: 'flex', flexDirection: 'column', gap: 6 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 11.5, fontFamily: 'var(--font-mono)' }}>
                <span style={{ color: 'var(--fg)' }}>{preview.path}</span>
                <button type="button" className="t3-icon-btn" style={{ width: 22, height: 22 }} onClick={() => setPreview(null)}>
                  <X size={12} />
                </button>
              </div>
              <pre className="t3-log" style={{ margin: 0, maxHeight: 260 }}>{preview.content.slice(0, 6000)}</pre>
            </div>
          )}
        </div>
      ) : (
        <div style={{ flex: 1, minHeight: 0, display: 'flex', flexDirection: 'column' }}>
          {/* Orchestrator HUD */}
          <div
            style={{
              padding: '10px 12px',
              borderBottom: '1px solid var(--border)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 6,
              flexWrap: 'wrap',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              <span className={`t3-pill ${orchestrator.enabled ? 'green' : ''}`}>
                {orchestrator.enabled ? '/goal ACTIVE' : 'Standby'}
              </span>
              {session && (
                <span className="t3-pill">
                  R{session.current_round}/{session.max_rounds} · {session.status}
                </span>
              )}
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              {session && (
                <span className="t3-pill" style={{ fontFamily: 'var(--font-mono)' }}>
                  <Zap size={10} />
                  <span>{session.aggregate_tps.toFixed(1)} tok/s</span>
                </span>
              )}
              {session && ['planning', 'running', 'verifying'].includes(session.status) && (
                <button type="button" className="t3-btn t3-btn-danger" style={{ height: 24, padding: '0 8px', fontSize: 11 }} onClick={onStopGoal}>
                  <Square size={10} />
                  <span>Stop</span>
                </button>
              )}
            </div>
          </div>

          {!session ? (
            <div style={{ flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', padding: 24, textAlign: 'center', gap: 8 }}>
              <MessageSquare size={22} style={{ color: 'var(--fg-muted)' }} />
              <div style={{ fontWeight: 550, fontSize: 13.5 }}>Shared Message Board</div>
              <p style={{ margin: 0, fontSize: 12.5, color: 'var(--fg-muted)', maxWidth: 300 }}>
                Type <code>/orchestrator</code> in chat once vLLM is running, then send any objective to launch parallel subagents here.
              </p>
            </div>
          ) : (
            <div style={{ flex: 1, minHeight: 0, display: 'flex', flexDirection: 'column' }}>
              {/* Acceptance Criteria */}
              {session.acceptance_criteria.length > 0 && (
                <div style={{ padding: '8px 12px', borderBottom: '1px solid var(--border)', display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                  {session.acceptance_criteria.map((c, idx) => (
                    <span key={idx} className={`t3-pill ${c.met ? 'green' : ''}`} style={{ fontSize: 10.5 }}>
                      {c.met ? <CheckCircle2 size={10} /> : <Circle size={9} />}
                      <span>{c.text}</span>
                    </span>
                  ))}
                </div>
              )}

              {/* Subagent pills bar */}
              <div style={{ padding: '8px 12px', borderBottom: '1px solid var(--border)', display: 'flex', gap: 6, overflowX: 'auto' }}>
                <button
                  type="button"
                  className={`t3-seg-btn ${selectedAgent === null ? 'active' : ''}`}
                  style={{ border: '1px solid var(--border)', whiteSpace: 'nowrap' }}
                  onClick={() => setSelectedAgent(null)}
                >
                  Board ({session.messages.length})
                </button>
                {session.subagents.map((s) => (
                  <button
                    key={s.handle}
                    type="button"
                    className={`t3-seg-btn ${selectedAgent === s.handle ? 'active' : ''}`}
                    style={{
                      border: '1px solid var(--border)',
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: 5,
                      whiteSpace: 'nowrap',
                      fontFamily: 'var(--font-mono)',
                      fontSize: 11.5,
                    }}
                    onClick={() => setSelectedAgent(s.handle)}
                  >
                    <span
                      className="t3-dot"
                      style={{
                        background:
                          s.status === 'done'
                            ? 'var(--green)'
                            : s.status === 'failed'
                              ? 'var(--red)'
                              : s.status === 'working' || s.status === 'thinking'
                                ? 'var(--primary)'
                                : 'var(--fg-subtle)',
                      }}
                    />
                    <span>{s.handle}</span>
                  </button>
                ))}
              </div>

              {activeSubagent ? (
                <div style={{ flex: 1, overflowY: 'auto', padding: 12, display: 'flex', flexDirection: 'column', gap: 10 }}>
                  <div style={{ fontSize: 12, fontFamily: 'var(--font-mono)', color: 'var(--fg-muted)' }}>
                    {activeSubagent.role} · {activeSubagent.model_id} · {activeSubagent.status} · {activeSubagent.tps} tok/s
                  </div>
                  {activeSubagent.live_thought && (
                    <pre className="t3-log" style={{ margin: 0 }}>{activeSubagent.live_thought}</pre>
                  )}
                  {activeSubagent.live_output && (
                    <div className="t3-card" style={{ padding: 12 }}>
                      <RichMarkdown content={activeSubagent.live_output} />
                    </div>
                  )}
                  {activeSubagent.tool_calls.map((tc) => (
                    <div key={tc.id} className="t3-tool-row">
                      <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontFamily: 'var(--font-mono)' }}>
                        <Wrench size={11} />
                        <strong>{tc.tool}</strong>
                        <span className={`t3-pill ${tc.ok ? 'green' : 'red'}`}>{tc.ok ? 'OK' : 'ERR'}</span>
                      </div>
                      <pre className="t3-log" style={{ marginTop: 6, maxHeight: 100 }}>{tc.result}</pre>
                    </div>
                  ))}
                </div>
              ) : (
                <>
                  <div style={{ padding: '6px 12px', borderBottom: '1px solid var(--border)', display: 'flex', gap: 4 }}>
                    {CHANNELS.map((ch) => (
                      <button
                        key={ch}
                        type="button"
                        className={`t3-seg-btn ${channel === ch ? 'active' : ''}`}
                        style={{ fontSize: 11.5 }}
                        onClick={() => setChannel(ch)}
                      >
                        <Hash size={10} style={{ display: 'inline', marginRight: 2 }} />
                        {ch.slice(1)}
                      </button>
                    ))}
                  </div>

                  <div style={{ flex: 1, overflowY: 'auto', padding: 12, display: 'flex', flexDirection: 'column', gap: 10 }}>
                    {filteredMessages.map((m) => (
                      <div key={m.id} className="t3-card" style={{ padding: '10px 12px' }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4, fontSize: 11.5 }}>
                          <span style={{ fontFamily: 'var(--font-mono)', fontWeight: 600, color: 'var(--fg)' }}>
                            {m.sender}
                            {m.to_handle ? ` → ${m.to_handle}` : ''}
                          </span>
                          <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.5, color: 'var(--fg-subtle)' }}>
                            {m.channel} · {new Date(m.timestamp).toLocaleTimeString()}
                          </span>
                        </div>
                        <div style={{ fontSize: 12.5 }}>
                          <RichMarkdown content={m.content} />
                        </div>
                      </div>
                    ))}
                  </div>

                  <form
                    onSubmit={sendBoardMessage}
                    style={{ padding: 10, borderTop: '1px solid var(--border)', display: 'flex', gap: 6 }}
                  >
                    <input
                      className="t3-input"
                      value={msgText}
                      onChange={(e) => setMsgText(e.target.value)}
                      placeholder={`Message ${channel} (@agent or @all)...`}
                    />
                    <button type="submit" className="t3-btn t3-btn-primary" disabled={sending || !msgText.trim()}>
                      <Send size={12} />
                    </button>
                  </form>
                </>
              )}
            </div>
          )}
        </div>
      )}
    </aside>
  );
}
