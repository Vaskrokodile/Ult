import {
  Cpu,
  GitBranch,
  Kanban,
  KeyRound,
  Minus,
  Network,
  SlidersHorizontal,
  Sparkles,
  Square,
  X,
} from 'lucide-react';
import type { GitStatusDTO, OrchestratorStatusDTO, ViewMode, VllmStatusDTO } from '../types';

interface TauriInternals {
  invoke?: (cmd: string, args?: Record<string, unknown>) => Promise<unknown>;
}

function getTauriInvoke(): ((cmd: string, args?: Record<string, unknown>) => Promise<unknown>) | null {
  const w = window as unknown as { __TAURI_INTERNALS__?: TauriInternals };
  return w.__TAURI_INTERNALS__?.invoke ?? null;
}

export interface TopNavBarProps {
  activeView: ViewMode;
  onNavigate: (view: ViewMode) => void;
  gitStatus: GitStatusDTO | null;
  loadedCount: number;
  vllmStatus: VllmStatusDTO | null;
  orchestrator: OrchestratorStatusDTO | null;
}

export function TopNavBar({
  activeView,
  onNavigate,
  gitStatus,
  loadedCount,
  vllmStatus,
  orchestrator,
}: TopNavBarProps) {
  const tauriInvoke = getTauriInvoke();
  const repoName = gitStatus?.repo || 'ult';
  const branchName = gitStatus?.branch || 'ult-desktop';

  const sendCtrl = (action: 'minimize' | 'maximize' | 'close') => {
    tauriInvoke?.('window_control', { action }).catch(() => {});
  };

  return (
    <header className="board-topbar drag-region unified-topbar" style={{ height: 46 }}>
      <div className="board-topbar-left no-drag">
        <div className="board-brand" style={{ gap: 7, fontWeight: 700, letterSpacing: '-0.02em' }}>
          <span
            style={{
              width: 20,
              height: 20,
              borderRadius: 5,
              background: 'var(--indigo-600)',
              color: '#fff',
              display: 'inline-flex',
              alignItems: 'center',
              justifyContent: 'center',
              fontSize: 11,
              fontFamily: 'var(--font-mono)',
            }}
          >
            U
          </span>
          <span>ult</span>
        </div>

        <nav
          aria-label="Primary navigation"
          style={{ display: 'inline-flex', alignItems: 'center', gap: 3, marginLeft: 8 }}
        >
          <button
            type="button"
            className={`board-subview-btn ${activeView === 'workspace' ? 'active' : ''}`}
            onClick={() => onNavigate('workspace')}
          >
            <Sparkles size={12} style={{ marginRight: 5 }} />
            <span>Workspace</span>
          </button>

          <button
            type="button"
            className={`board-subview-btn ${activeView === 'board' ? 'active' : ''}`}
            onClick={() => onNavigate('board')}
          >
            <Kanban size={12} style={{ marginRight: 5 }} />
            <span>Board</span>
          </button>

          <button
            type="button"
            className={`board-subview-btn ${activeView === 'parameters' ? 'active' : ''}`}
            onClick={() => onNavigate('parameters')}
          >
            <SlidersHorizontal size={12} style={{ marginRight: 5 }} />
            <span>Parameters</span>
          </button>

          <button
            type="button"
            className={`board-subview-btn ${activeView === 'api' ? 'active' : ''}`}
            onClick={() => onNavigate('api')}
          >
            <KeyRound size={12} style={{ marginRight: 5 }} />
            <span>API Keys</span>
          </button>
        </nav>
      </div>

      <div className="board-topbar-right no-drag" style={{ gap: 8 }}>
        {orchestrator?.enabled && (
          <span className="ult-pill indigo" title="Orchestrator Mode + /goal Loop Active">
            <Network size={11} />
            <span>Orchestrator · /goal ON</span>
          </span>
        )}

        <button
          type="button"
          className={`ult-pill ${vllmStatus?.healthy ? 'green' : 'amber'}`}
          style={{ cursor: 'pointer' }}
          onClick={() => onNavigate('parameters')}
          title="Configure vLLM & Models in Parameters"
        >
          <Cpu size={11} />
          <span>{vllmStatus?.healthy ? 'vLLM Ready' : 'vLLM Off'}</span>
          <span style={{ opacity: 0.6 }}>·</span>
          <span>{loadedCount} loaded</span>
        </button>

        <span className="t3-repo-chip" style={{ height: 26 }}>
          <span>{repoName}</span>
          <span style={{ color: '#71717A' }}>·</span>
          <GitBranch size={11} />
          <span>{branchName}</span>
        </span>

        {tauriInvoke && (
          <div className="win-controls no-drag">
            <button type="button" className="win-ctrl-btn" aria-label="Minimize" onClick={() => sendCtrl('minimize')}>
              <Minus size={13} />
            </button>
            <button type="button" className="win-ctrl-btn" aria-label="Maximize" onClick={() => sendCtrl('maximize')}>
              <Square size={11} />
            </button>
            <button type="button" className="win-ctrl-btn close" aria-label="Close" onClick={() => sendCtrl('close')}>
              <X size={13} />
            </button>
          </div>
        )}
      </div>
    </header>
  );
}
