import { useState } from 'react';
import { ArrowRight, Plus, Trash2 } from 'lucide-react';
import { ultApi } from '../lib/api';
import type { BoardColumnId, TaskCard, UsageStatsDTO } from '../types';

const COLUMNS: Array<{ id: BoardColumnId; label: string; dot: string }> = [
  { id: 'working', label: 'Working', dot: 'var(--primary)' },
  { id: 'needs_you', label: 'Needs You', dot: 'var(--red)' },
  { id: 'in_review', label: 'In Review', dot: 'var(--amber)' },
  { id: 'ready_to_merge', label: 'Done', dot: 'var(--green)' },
];

const NEXT_COL: Record<BoardColumnId, BoardColumnId> = {
  working: 'in_review',
  needs_you: 'working',
  in_review: 'ready_to_merge',
  ready_to_merge: 'working',
};

interface BoardViewProps {
  tasks: TaskCard[];
  usage: UsageStatsDTO;
  onRefreshAll: () => Promise<void>;
  onToast: (msg: string) => void;
}

export function BoardView({ tasks, usage, onRefreshAll, onToast }: BoardViewProps) {
  const [title, setTitle] = useState('');

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!title.trim()) return;
    await ultApi.createTask({ title: title.trim() });
    setTitle('');
    await onRefreshAll();
    onToast('Task added');
  };

  return (
    <div className="t3-page">
      <div className="t3-page-inner" style={{ maxWidth: 1240 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', flexWrap: 'wrap', gap: 12 }}>
          <div>
            <h1 className="t3-page-title">Board</h1>
            <p className="t3-page-sub">
              Live orchestrator DAG tasks · {usage.subagents_spawned} subagents spawned · {usage.total_tokens.toLocaleString()} tokens
            </p>
          </div>
          <form onSubmit={handleCreate} style={{ display: 'flex', gap: 8 }}>
            <input
              className="t3-input"
              style={{ width: 240 }}
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="New task..."
            />
            <button type="submit" className="t3-btn t3-btn-primary">
              <Plus size={12} />
              <span>Add</span>
            </button>
          </form>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, minmax(0, 1fr))', gap: 14 }}>
          {COLUMNS.map((col) => {
            const colTasks = tasks.filter((t) => t.column === col.id);
            return (
              <div key={col.id} className="t3-card" style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 10 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', paddingBottom: 8, borderBottom: '1px solid var(--border)' }}>
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: 7, fontSize: 12.5, fontWeight: 550 }}>
                    <span className="t3-dot" style={{ background: col.dot }} />
                    <span>{col.label}</span>
                  </span>
                  <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--fg-subtle)' }}>{colTasks.length}</span>
                </div>

                {colTasks.length === 0 ? (
                  <div style={{ fontSize: 12, color: 'var(--fg-subtle)', padding: '6px 2px' }}>Empty</div>
                ) : (
                  colTasks.map((task) => (
                    <div key={task.id} className="t3-card" style={{ background: 'var(--bg)', padding: 12, display: 'flex', flexDirection: 'column', gap: 6 }}>
                      <div style={{ fontWeight: 550, fontSize: 12.5 }}>{task.title}</div>
                      {task.description && (
                        <div style={{ fontSize: 11.5, color: 'var(--fg-muted)' }}>{task.description.slice(0, 140)}</div>
                      )}
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: 4 }}>
                        <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.5, color: 'var(--fg-subtle)' }}>
                          {task.model || task.source}
                        </span>
                        <div style={{ display: 'flex', gap: 4 }}>
                          <button
                            type="button"
                            className="t3-icon-btn"
                            style={{ width: 24, height: 24 }}
                            onClick={async () => {
                              await ultApi.moveTask(task.id, NEXT_COL[col.id]);
                              await onRefreshAll();
                            }}
                          >
                            <ArrowRight size={12} />
                          </button>
                          <button
                            type="button"
                            className="t3-icon-btn"
                            style={{ width: 24, height: 24 }}
                            onClick={async () => {
                              await ultApi.deleteTask(task.id);
                              await onRefreshAll();
                            }}
                          >
                            <Trash2 size={12} />
                          </button>
                        </div>
                      </div>
                    </div>
                  ))
                )}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
