import { useState } from 'react';
import {
  Folder,
  Kanban,
  KeyRound,
  Moon,
  PanelLeftClose,
  Plus,
  Search,
  SlidersHorizontal,
  SquarePen,
  Sun,
  Trash2,
} from 'lucide-react';
import type {
  GitStatusDTO,
  HardwareProfileDTO,
  OrchestratorStatusDTO,
  ViewMode,
  VllmStatusDTO,
  WorkspaceThreadDTO,
} from '../types';

interface T3SidebarProps {
  collapsed: boolean;
  onToggleCollapse: () => void;
  activeView: ViewMode;
  onNavigate: (view: ViewMode) => void;
  threads: WorkspaceThreadDTO[];
  activeThreadId: string;
  onSelectThread: (id: string) => void;
  onNewThread: () => void;
  onDeleteThread: (id: string) => void;
  gitStatus: GitStatusDTO | null;
  hardware: HardwareProfileDTO | null;
  loadedCount: number;
  vllmStatus: VllmStatusDTO | null;
  orchestrator: OrchestratorStatusDTO;
  taskCount: number;
  theme: 'dark' | 'light';
  onToggleTheme: () => void;
}

export function T3Sidebar({
  collapsed,
  onToggleCollapse,
  activeView,
  onNavigate,
  threads,
  activeThreadId,
  onSelectThread,
  onNewThread,
  onDeleteThread,
  gitStatus,
  hardware,
  loadedCount,
  vllmStatus,
  orchestrator,
  taskCount,
  theme,
  onToggleTheme,
}: T3SidebarProps) {
  const [query, setQuery] = useState('');

  const filtered = threads.filter((t) =>
    !query.trim() ? true : t.title.toLowerCase().includes(query.toLowerCase())
  );
  const gpu = hardware?.primary_gpu;

  return (
    <aside className={`t3-sidebar ${collapsed ? 'collapsed' : ''}`} aria-label="Sidebar">
      {/* Top Header */}
      <div className="t3-sidebar-top">
        <div className="t3-brand">
          <span className="t3-brand-mark">U</span>
          <span>ult</span>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 2 }}>
          <button
            type="button"
            className="t3-icon-btn"
            title="New thread"
            onClick={() => {
              onNewThread();
              onNavigate('workspace');
            }}
          >
            <SquarePen size={15} />
          </button>
          <button
            type="button"
            className="t3-icon-btn"
            title="Collapse sidebar"
            onClick={onToggleCollapse}
          >
            <PanelLeftClose size={15} />
          </button>
        </div>
      </div>

      {/* Search Threads */}
      <div className="t3-sidebar-search">
        <div style={{ position: 'relative' }}>
          <Search
            size={13}
            style={{
              position: 'absolute',
              left: 9,
              top: '50%',
              transform: 'translateY(-50%)',
              color: 'var(--fg-subtle)',
              pointerEvents: 'none',
            }}
          />
          <input
            className="t3-search-input"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search threads..."
          />
        </div>
      </div>

      {/* Project + Threads List */}
      <div className="t3-sidebar-scroll">
        <div className="t3-project-header">
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            <Folder size={13} />
            <span>{gitStatus?.repo || 'polynomial-for-AI'}</span>
          </span>
          <button
            type="button"
            className="t3-icon-btn"
            style={{ width: 22, height: 22 }}
            title="New thread in project"
            onClick={() => {
              onNewThread();
              onNavigate('workspace');
            }}
          >
            <Plus size={13} />
          </button>
        </div>

        {filtered.map((th) => {
          const isActive = activeView === 'workspace' && th.id === activeThreadId;
          const isRunning = th.turns.some((t) => t.runStatus === 'running');
          return (
            <div
              key={th.id}
              className={`t3-thread-row ${isActive ? 'active' : ''}`}
              role="button"
              tabIndex={0}
              onClick={() => {
                onSelectThread(th.id);
                onNavigate('workspace');
              }}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  onSelectThread(th.id);
                  onNavigate('workspace');
                }
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 7, minWidth: 0, flex: 1 }}>
                <span
                  className="t3-dot"
                  style={{
                    background: isRunning
                      ? 'var(--primary)'
                      : orchestrator.enabled && isActive
                        ? 'var(--green)'
                        : 'var(--border-strong)',
                  }}
                />
                <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                  {th.title || 'New thread'}
                </span>
              </div>
              {threads.length > 1 && (
                <button
                  type="button"
                  className="t3-thread-del"
                  title="Delete thread"
                  onClick={(e) => {
                    e.stopPropagation();
                    onDeleteThread(th.id);
                  }}
                >
                  <Trash2 size={12} />
                </button>
              )}
            </div>
          );
        })}
      </div>

      {/* Footer Navigation (T3 Code minimal rows) */}
      <div className="t3-sidebar-footer">
        <button
          type="button"
          className={`t3-nav-row ${activeView === 'board' ? 'active' : ''}`}
          onClick={() => onNavigate('board')}
        >
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
            <Kanban size={14} />
            <span>Board</span>
          </span>
          {taskCount > 0 && (
            <span style={{ fontSize: 11, fontFamily: 'var(--font-mono)', color: 'var(--fg-subtle)' }}>
              {taskCount}
            </span>
          )}
        </button>

        <button
          type="button"
          className={`t3-nav-row ${activeView === 'parameters' ? 'active' : ''}`}
          onClick={() => onNavigate('parameters')}
        >
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
            <SlidersHorizontal size={14} />
            <span>Parameters</span>
          </span>
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5, fontSize: 11, fontFamily: 'var(--font-mono)' }}>
            <span
              className="t3-dot"
              style={{ background: vllmStatus?.healthy || loadedCount > 0 ? 'var(--green)' : 'var(--fg-subtle)' }}
            />
            <span>{loadedCount}</span>
          </span>
        </button>

        <button
          type="button"
          className={`t3-nav-row ${activeView === 'api' ? 'active' : ''}`}
          onClick={() => onNavigate('api')}
        >
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
            <KeyRound size={14} />
            <span>API Keys</span>
          </span>
          <span style={{ fontSize: 11, fontFamily: 'var(--font-mono)', color: 'var(--fg-subtle)' }}>/v1</span>
        </button>

        <div className="t3-hw-foot">
          <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
            {gpu ? `${gpu.name.replace('NVIDIA GeForce ', '')} · ${gpu.vram_total_gb.toFixed(0)}G` : 'Local CPU'}
          </span>
          <button
            type="button"
            className="t3-icon-btn"
            style={{ width: 24, height: 24 }}
            title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}
            onClick={onToggleTheme}
          >
            {theme === 'dark' ? <Sun size={13} /> : <Moon size={13} />}
          </button>
        </div>
      </div>
    </aside>
  );
}
