import { useState } from 'react';
import {
  Archive,
  ArrowRight,
  Cpu,
  GitBranch,
  GitMerge,
  GitPullRequest,
  Loader2,
  Network,
  Plus,
  Sparkles,
  Trash2,
} from 'lucide-react';
import { ultApi } from '../lib/api';
import type { BoardColumnId, TaskCard, UsageStatsDTO } from '../types';

const COLUMNS: Array<{ id: BoardColumnId; label: string; dot: string }> = [
  { id: 'working', label: 'Working', dot: '#3b82f6' },
  { id: 'needs_you', label: 'Needs you', dot: '#f87171' },
  { id: 'in_review', label: 'In review', dot: '#fbbf24' },
  { id: 'ready_to_merge', label: 'Ready to merge', dot: '#34d399' },
];

const NEXT_COL: Record<BoardColumnId, BoardColumnId> = {
  working: 'in_review',
  needs_you: 'working',
  in_review: 'ready_to_merge',
  ready_to_merge: 'working',
};

function timeAgo(ts: number): string {
  const diff = Math.max(1, Math.floor((Date.now() - ts) / 60000));
  if (diff < 60) return `${diff}m ago`;
  const hrs = Math.floor(diff / 60);
  if (hrs < 24) return `${hrs}h ago`;
  return `${Math.floor(hrs / 24)}d ago`;
}

interface BoardViewProps {
  tasks: TaskCard[];
  usage: UsageStatsDTO;
  orchestratorEnabled?: boolean;
  onRefreshAll: () => Promise<void>;
  onToast: (msg: string) => void;
}

export function BoardView({
  tasks,
  usage,
  orchestratorEnabled = false,
  onRefreshAll,
  onToast,
}: BoardViewProps) {
  const [showNew, setShowNew] = useState(false);
  const [title, setTitle] = useState('');
  const [branch, setBranch] = useState('ult-desktop');
  const [column, setColumn] = useState<BoardColumnId>('working');
  const [archivedCount, setArchivedCount] = useState(0);

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!title.trim()) return;
    await ultApi.createTask({ title: title.trim(), branch: branch.trim() || 'ult-desktop', column });
    setTitle('');
    setShowNew(false);
    await onRefreshAll();
    onToast('Task created on Board');
  };

  const handleMergeAndArchive = async (task: TaskCard) => {
    await ultApi.deleteTask(task.id);
    setArchivedCount((n) => n + 1);
    await onRefreshAll();
    onToast(`Merged & archived "${task.title}"`);
  };

  return (
    <div className="board-shell">
      {/* Clean Board Topbar — NO macOS traffic lights, NO pixel mascot */}
      <header className="t3-topbar">
        <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          <span style={{ fontWeight: 600, fontSize: 15, letterSpacing: '-0.02em' }}>Board</span>
          <span className="t3-pill" style={{ fontFamily: 'var(--font-mono)' }}>
            {usage.subagents_spawned} agents · {usage.total_tokens.toLocaleString()} tok
          </span>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <span className={`t3-pill ${orchestratorEnabled ? 'green' : ''}`}>
            <Network size={11} />
            <span>{orchestratorEnabled ? 'Orchestrator Active' : 'Orchestrator'}</span>
          </span>
          <button
            type="button"
            className="t3-btn t3-btn-primary"
            style={{ height: 32, borderRadius: 9, padding: '0 13px', fontWeight: 600 }}
            onClick={() => setShowNew((v) => !v)}
          >
            <Plus size={14} />
            <span>Task</span>
          </button>
        </div>
      </header>

      {/* Inline New Task Composer */}
      {showNew && (
        <form
          onSubmit={handleCreate}
          style={{
            padding: '10px 18px',
            borderBottom: '1px solid var(--border)',
            background: 'rgba(10, 15, 30, 0.72)',
            backdropFilter: 'blur(16px)',
            display: 'flex',
            alignItems: 'center',
            gap: 8,
            flexWrap: 'wrap',
          }}
        >
          <input
            className="t3-input"
            style={{ flex: 2, minWidth: 220 }}
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            placeholder="Task title (e.g. Verify CUDA kernel throughput at 128K)..."
            autoFocus
            required
          />
          <input
            className="t3-input"
            style={{ width: 170, fontFamily: 'var(--font-mono)' }}
            value={branch}
            onChange={(e) => setBranch(e.target.value)}
            placeholder="branch-name"
          />
          <select
            className="t3-select"
            style={{ width: 155 }}
            value={column}
            onChange={(e) => setColumn(e.target.value as BoardColumnId)}
          >
            {COLUMNS.map((c) => (
              <option key={c.id} value={c.id}>{c.label}</option>
            ))}
          </select>
          <button type="submit" className="t3-btn t3-btn-primary">Create</button>
          <button type="button" className="t3-btn" onClick={() => setShowNew(false)}>Cancel</button>
        </form>
      )}

      {/* 4 Hairline-Separated Kanban Columns (Exact Screenshot Structure) */}
      <div className="board-columns">
        {COLUMNS.map((col) => {
          const colTasks = tasks.filter((t) => t.column === col.id);
          return (
            <section key={col.id} className="board-col" aria-label={col.label}>
              <div className="board-col-head">
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
                  <span className="t3-dot" style={{ background: col.dot, width: 8, height: 8 }} />
                  <span>{col.label}</span>
                </span>
                <span style={{ fontFamily: 'var(--font-mono)', fontSize: 12, color: 'var(--fg-muted)' }}>
                  {colTasks.length}
                </span>
              </div>

              {colTasks.length === 0 ? (
                <div style={{ padding: '14px 6px', fontSize: 12, color: 'var(--fg-subtle)' }}>
                  No tasks in {col.label.toLowerCase()}
                </div>
              ) : (
                colTasks.map((task) => {
                  const isNeedsYou = col.id === 'needs_you';
                  const isWorking = col.id === 'working';
                  const isReview = col.id === 'in_review';
                  const isReady = col.id === 'ready_to_merge';

                  return (
                    <article
                      key={task.id}
                      className={`board-card ${isNeedsYou ? 'needs-you' : ''}`}
                    >
                      {/* Top: Icon + Title */}
                      <div style={{ display: 'flex', alignItems: 'flex-start', gap: 9 }}>
                        <span
                          style={{
                            width: 20,
                            height: 20,
                            borderRadius: 6,
                            background: 'rgba(59, 130, 246, 0.14)',
                            color: isNeedsYou ? 'var(--red)' : isReady ? 'var(--green)' : '#60a5fa',
                            display: 'inline-flex',
                            alignItems: 'center',
                            justifyContent: 'center',
                            flexShrink: 0,
                            marginTop: 2,
                          }}
                        >
                          {task.source === 'subagent' ? <Sparkles size={12} /> : <Cpu size={12} />}
                        </span>
                        <div style={{ fontWeight: 560, fontSize: 13.5, lineHeight: 1.35, color: 'var(--fg)', flex: 1 }}>
                          {task.title}
                        </div>
                      </div>

                      {/* Branch Row */}
                      <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 11.5, fontFamily: 'var(--font-mono)', color: 'var(--fg-muted)' }}>
                        <GitBranch size={11} />
                        <span>{task.branch || 'ult-desktop'}</span>
                      </div>

                      {/* PR / Model Metadata Row */}
                      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontSize: 11.5, fontFamily: 'var(--font-mono)', color: 'var(--fg-soft)' }}>
                        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                          <GitPullRequest
                            size={12}
                            style={{ color: isReady ? 'var(--green)' : isNeedsYou ? 'var(--red)' : 'var(--amber)' }}
                          />
                          <span>#{task.id.slice(-4)}</span>
                          {task.model && <span style={{ color: 'var(--fg-muted)' }}>· {task.model}</span>}
                        </span>

                        <div style={{ display: 'inline-flex', gap: 2 }}>
                          {!isReady && (
                            <button
                              type="button"
                              className="t3-icon-btn"
                              style={{ width: 22, height: 22 }}
                              title="Advance stage"
                              onClick={async () => {
                                await ultApi.moveTask(task.id, NEXT_COL[col.id]);
                                await onRefreshAll();
                              }}
                            >
                              <ArrowRight size={12} />
                            </button>
                          )}
                          <button
                            type="button"
                            className="t3-icon-btn"
                            style={{ width: 22, height: 22 }}
                            title="Delete task"
                            onClick={async () => {
                              await ultApi.deleteTask(task.id);
                              await onRefreshAll();
                            }}
                          >
                            <Trash2 size={11} />
                          </button>
                        </div>
                      </div>

                      {/* Footer Status / Merge CTA */}
                      <div className="board-card-foot">
                        {isWorking && (
                          <>
                            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6, color: '#60a5fa' }}>
                              <Loader2 size={12} className="spin" />
                              <span>{task.status_label || 'Working'}</span>
                            </span>
                            <span style={{ color: 'var(--fg-subtle)', fontFamily: 'var(--font-mono)' }}>
                              {timeAgo(task.updated_at)}
                            </span>
                          </>
                        )}

                        {isNeedsYou && (
                          <>
                            <span style={{ color: 'var(--red)', fontWeight: 500 }}>Changes requested</span>
                            <span style={{ color: 'var(--fg-subtle)', fontFamily: 'var(--font-mono)' }}>
                              {timeAgo(task.updated_at)}
                            </span>
                          </>
                        )}

                        {isReview && (
                          <>
                            <span style={{ color: 'var(--amber)', fontWeight: 500 }}>Awaiting review</span>
                            <span style={{ color: 'var(--fg-subtle)', fontFamily: 'var(--font-mono)' }}>
                              {timeAgo(task.updated_at)}
                            </span>
                          </>
                        )}

                        {isReady && (
                          <>
                            <div style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
                              <span style={{ color: 'var(--green)', fontWeight: 550 }}>Mergeable</span>
                              <span style={{ color: 'var(--fg-subtle)', fontFamily: 'var(--font-mono)' }}>
                                {timeAgo(task.updated_at)}
                              </span>
                            </div>
                            <button
                              type="button"
                              className="board-merge-btn"
                              onClick={() => void handleMergeAndArchive(task)}
                            >
                              <GitMerge size={12} />
                              <span>Merge</span>
                            </button>
                          </>
                        )}
                      </div>
                    </article>
                  );
                })
              )}
            </section>
          );
        })}
      </div>

      {/* Bottom Archived Sessions Bar (matches screenshot) */}
      <footer className="board-archived-bar">
        <Archive size={13} />
        <span>Archived sessions</span>
        <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--fg-soft)' }}>{archivedCount}</span>
      </footer>
    </div>
  );
}
