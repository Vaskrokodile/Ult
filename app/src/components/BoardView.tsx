import { useState } from 'react';
import { ArrowRight, Plus, Trash2 } from 'lucide-react';
import { ultApi } from '../lib/api';
import type { BoardColumnId, TaskCard, UsageStatsDTO } from '../types';

const COLUMNS: Array<{ id: BoardColumnId; label: string; dot: string }> = [
  { id: 'working', label: 'Working', dot: '#3B66F5' },
  { id: 'needs_you', label: 'Needs You', dot: '#E05A4F' },
  { id: 'in_review', label: 'In Review', dot: '#E5A032' },
  { id: 'ready_to_merge', label: 'Done / Ready', dot: '#2CC873' },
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
    onToast('Task created on Board');
  };

  return (
    <div className="ult-page-scroll">
      <div className="ult-container">
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <h2 style={{ fontSize: 16, fontWeight: 600, margin: 0 }}>Orchestrator Task Board</h2>
            <span className="ult-pill">{tasks.length} tasks</span>
            <span className="ult-pill indigo">{usage.subagents_spawned} subagents spawned</span>
            <span className="ult-pill">{usage.total_tokens.toLocaleString()} tokens</span>
          </div>

          <form onSubmit={handleCreate} style={{ display: 'flex', gap: 8 }}>
            <input
              className="ult-input"
              style={{ width: 260 }}
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="Add manual task card..."
            />
            <button type="submit" className="ult-btn ult-btn-primary">
              <Plus size={12} />
              <span>Add Task</span>
            </button>
          </form>
        </div>

        <div className="ult-kanban-grid">
          {COLUMNS.map((col) => {
            const colTasks = tasks.filter((t) => t.column === col.id);
            return (
              <div key={col.id} className="ult-kanban-col">
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', paddingBottom: 6, borderBottom: '1px solid var(--b-border)' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: 12.5, fontWeight: 600 }}>
                    <span style={{ width: 8, height: 8, borderRadius: 999, background: col.dot }} />
                    <span>{col.label}</span>
                  </div>
                  <span className="ult-muted" style={{ fontFamily: 'var(--font-mono)', fontSize: 11 }}>
                    {colTasks.length}
                  </span>
                </div>

                {colTasks.length === 0 ? (
                  <div className="ult-muted" style={{ fontSize: 12, padding: '8px 2px' }}>
                    Empty column
                  </div>
                ) : (
                  colTasks.map((task) => (
                    <div key={task.id} className="ult-board-msg">
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 6 }}>
                        <span style={{ fontWeight: 600, fontSize: 12.5 }}>{task.title}</span>
                        <span className="ult-pill" style={{ fontSize: 10 }}>{task.status_label}</span>
                      </div>
                      {task.description && (
                        <p className="ult-muted" style={{ fontSize: 11.5, margin: 0 }}>
                          {task.description.slice(0, 160)}
                        </p>
                      )}
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: 4 }}>
                        <span className="ult-muted" style={{ fontFamily: 'var(--font-mono)', fontSize: 10.5 }}>
                          {task.model || task.source}
                        </span>
                        <div style={{ display: 'flex', gap: 4 }}>
                          <button
                            type="button"
                            className="ult-btn"
                            style={{ height: 24, padding: '0 7px', fontSize: 11 }}
                            title="Advance column"
                            onClick={async () => {
                              await ultApi.moveTask(task.id, NEXT_COL[col.id]);
                              await onRefreshAll();
                            }}
                          >
                            <ArrowRight size={11} />
                          </button>
                          <button
                            type="button"
                            className="ult-btn ult-btn-danger"
                            style={{ height: 24, padding: '0 7px', fontSize: 11 }}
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
