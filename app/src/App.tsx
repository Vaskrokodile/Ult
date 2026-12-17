import { useCallback, useEffect, useState } from 'react';
import { PanelLeftOpen } from 'lucide-react';
import { ultApi, WS_BASE } from './lib/api';
import type {
  BoardMessageDTO,
  GitStatusDTO,
  HardwareProfileDTO,
  LoadedModelDTO,
  ModelCatalogItemDTO,
  OrchestratorCapacityDTO,
  OrchestratorStatusDTO,
  SubagentStateDTO,
  UltStateDTO,
  ViewMode,
  VllmStatusDTO,
  WorkspaceThreadDTO,
} from './types';
import { ApiGatewayView } from './components/ApiGatewayView';
import { AsciiBlackHole } from './components/AsciiBlackHole';
import { BoardView } from './components/BoardView';
import { ParametersView } from './components/ParametersView';
import { T3Sidebar } from './components/T3Sidebar';
import { WorkspaceView } from './components/WorkspaceView';

const EMPTY_ORCH: OrchestratorStatusDTO = {
  enabled: false,
  goal_enabled: false,
  vllm_endpoint: null,
  capacity: {},
  session: null,
};

const EMPTY_STATE: UltStateDTO = {
  tasks: [],
  threads: [],
  artifacts: [],
  usage: { total_turns: 0, total_tokens: 0, subagents_spawned: 0, commits_created: 0 },
};

const THREADS_STORAGE_KEY = 'ult_t3_threads_v1';

function createEmptyThread(): WorkspaceThreadDTO {
  const now = Date.now();
  return {
    id: `th-${now}-${Math.random().toString(36).slice(2, 6)}`,
    title: 'New thread',
    model_id: '',
    reasoning_level: 'thinking',
    turns: [],
    created_at: now,
    updated_at: now,
  };
}

function loadInitialThreads(): WorkspaceThreadDTO[] {
  try {
    const raw = localStorage.getItem(THREADS_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as WorkspaceThreadDTO[];
      if (Array.isArray(parsed) && parsed.length > 0) return parsed;
    }
  } catch {
    // ignore
  }
  return [createEmptyThread()];
}

export function App() {
  const [view, setView] = useState<ViewMode>('workspace');
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [theme, setTheme] = useState<'dark' | 'light'>(() =>
    localStorage.getItem('ult_theme') === 'light' ? 'light' : 'dark'
  );

  const [threads, setThreads] = useState<WorkspaceThreadDTO[]>(loadInitialThreads);
  const [activeThreadId, setActiveThreadId] = useState<string>(() => loadInitialThreads()[0].id);

  const [hardware, setHardware] = useState<HardwareProfileDTO | null>(null);
  const [gitStatus, setGitStatus] = useState<GitStatusDTO | null>(null);
  const [catalog, setCatalog] = useState<ModelCatalogItemDTO[]>([]);
  const [loadedModels, setLoadedModels] = useState<LoadedModelDTO[]>([]);
  const [vllmStatus, setVllmStatus] = useState<VllmStatusDTO | null>(null);
  const [vllmLogs, setVllmLogs] = useState<string[]>([]);
  const [capacity, setCapacity] = useState<OrchestratorCapacityDTO | null>(null);
  const [orchestrator, setOrchestrator] = useState<OrchestratorStatusDTO>(EMPTY_ORCH);
  const [state, setState] = useState<UltStateDTO>(EMPTY_STATE);
  const [toast, setToast] = useState<string | null>(null);

  useEffect(() => {
    document.documentElement.classList.toggle('light', theme === 'light');
    localStorage.setItem('ult_theme', theme);
  }, [theme]);

  useEffect(() => {
    try {
      localStorage.setItem(THREADS_STORAGE_KEY, JSON.stringify(threads.slice(0, 30)));
    } catch {
      // ignore
    }
  }, [threads]);

  const showToast = useCallback((msg: string) => setToast(msg), []);

  useEffect(() => {
    if (!toast) return;
    const t = window.setTimeout(() => setToast(null), 3200);
    return () => window.clearTimeout(t);
  }, [toast]);

  const refreshAll = useCallback(async () => {
    const [hw, git, cat, loaded, vllm, cap, orch, st] = await Promise.all([
      ultApi.getHardware().catch(() => null),
      ultApi.getGitStatus().catch(() => null),
      ultApi.getModelCatalog().catch(() => null),
      ultApi.getLoadedModels().catch(() => null),
      ultApi.getVllmStatus().catch(() => null),
      ultApi.getOrchestratorCapacity().catch(() => null),
      ultApi.getOrchestratorStatus().catch(() => null),
      ultApi.getState().catch(() => null),
    ]);
    if (hw) setHardware(hw);
    if (git) setGitStatus(git);
    if (cat) setCatalog(cat.models);
    if (loaded) setLoadedModels(loaded.models);
    if (vllm) {
      setVllmStatus(vllm);
      if (vllm.recent_logs.length > 0) setVllmLogs(vllm.recent_logs);
    }
    if (cap) setCapacity(cap);
    if (orch) setOrchestrator(orch);
    if (st) setState(st);
  }, []);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  useEffect(() => {
    const ws = new WebSocket(`${WS_BASE}/ws/events`);
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data) as { type: string; data: unknown };
        if (msg.type === 'vllm_log') {
          const line = (msg.data as { line?: string }).line;
          if (line) setVllmLogs((prev) => [...prev.slice(-200), line]);
        } else if (msg.type === 'models_changed' || msg.type === 'vllm_status_changed') {
          void refreshAll();
        } else if (msg.type === 'state_sync') {
          setState(msg.data as UltStateDTO);
        }
      } catch {
        // ignore
      }
    };
    return () => ws.close();
  }, [refreshAll]);

  useEffect(() => {
    const ws = new WebSocket(`${WS_BASE}/ws/orchestrator`);
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data) as { type: string; data: unknown };
        if (msg.type === 'orchestrator_state') {
          setOrchestrator(msg.data as OrchestratorStatusDTO);
        } else if (msg.type === 'board_message') {
          const bm = msg.data as BoardMessageDTO;
          setOrchestrator((prev) => {
            if (!prev.session) return prev;
            if (prev.session.messages.some((m) => m.id === bm.id)) return prev;
            return { ...prev, session: { ...prev.session, messages: [...prev.session.messages, bm] } };
          });
        } else if (msg.type === 'subagent_update') {
          const sub = msg.data as SubagentStateDTO;
          setOrchestrator((prev) => {
            if (!prev.session) return prev;
            const exists = prev.session.subagents.some((s) => s.handle === sub.handle);
            const nextSubs = exists
              ? prev.session.subagents.map((s) => (s.handle === sub.handle ? sub : s))
              : [...prev.session.subagents, sub];
            return { ...prev, session: { ...prev.session, subagents: nextSubs } };
          });
        }
      } catch {
        // ignore
      }
    };
    return () => ws.close();
  }, []);

  const activeThread = threads.find((t) => t.id === activeThreadId) ?? threads[0];

  const handleNewThread = () => {
    const fresh = createEmptyThread();
    setThreads((prev) => [fresh, ...prev]);
    setActiveThreadId(fresh.id);
  };

  const handleDeleteThread = (id: string) => {
    setThreads((prev) => {
      const next = prev.filter((t) => t.id !== id);
      if (next.length === 0) {
        const fresh = createEmptyThread();
        setActiveThreadId(fresh.id);
        return [fresh];
      }
      if (activeThreadId === id) setActiveThreadId(next[0].id);
      return next;
    });
  };

  const handleUpdateActiveThread = (updater: (prev: WorkspaceThreadDTO) => WorkspaceThreadDTO) => {
    setThreads((prev) => prev.map((t) => (t.id === activeThread.id ? updater(t) : t)));
  };

  return (
    <>
      <AsciiBlackHole theme={theme} />
      <div className="t3-app-shell">
      <T3Sidebar
        collapsed={sidebarCollapsed}
        onToggleCollapse={() => setSidebarCollapsed((v) => !v)}
        activeView={view}
        onNavigate={setView}
        threads={threads}
        activeThreadId={activeThread.id}
        onSelectThread={setActiveThreadId}
        onNewThread={handleNewThread}
        onDeleteThread={handleDeleteThread}
        gitStatus={gitStatus}
        hardware={hardware}
        loadedCount={loadedModels.length}
        vllmStatus={vllmStatus}
        orchestrator={orchestrator}
        taskCount={state.tasks.length}
        theme={theme}
        onToggleTheme={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
      />

      <main className="t3-main">
        {view === 'workspace' && (
          <WorkspaceView
            thread={activeThread}
            onUpdateThread={handleUpdateActiveThread}
            sidebarCollapsed={sidebarCollapsed}
            onExpandSidebar={() => setSidebarCollapsed(false)}
            loadedModels={loadedModels}
            hardware={hardware}
            gitStatus={gitStatus}
            vllmStatus={vllmStatus}
            orchestrator={orchestrator}
            onNavigate={setView}
            onRefreshAll={refreshAll}
            onToast={showToast}
          />
        )}

        {view !== 'workspace' && (
          <>
            {sidebarCollapsed && (
              <header className="t3-topbar">
                <button type="button" className="t3-icon-btn" onClick={() => setSidebarCollapsed(false)}>
                  <PanelLeftOpen size={15} />
                </button>
              </header>
            )}

            {view === 'board' && (
              <BoardView
                tasks={state.tasks}
                usage={state.usage}
                orchestratorEnabled={orchestrator.enabled}
                onRefreshAll={refreshAll}
                onToast={showToast}
              />
            )}

            {view === 'parameters' && (
              <ParametersView
                hardware={hardware}
                catalog={catalog}
                vllmStatus={vllmStatus}
                vllmLogs={vllmLogs}
                capacity={capacity}
                onRefreshAll={refreshAll}
                onToast={showToast}
              />
            )}

            {view === 'api' && (
              <ApiGatewayView loadedModels={loadedModels} onToast={showToast} />
            )}
          </>
        )}
      </main>

      {toast && (
        <div
          role="status"
          style={{
            position: 'fixed',
            right: 20,
            bottom: 20,
            background: 'var(--surface-raised)',
            border: '1px solid var(--border-strong)',
            color: 'var(--fg)',
            padding: '9px 14px',
            borderRadius: 10,
            fontSize: 12.5,
            boxShadow: '0 10px 30px rgba(0,0,0,0.4)',
            zIndex: 100,
          }}
        >
          {toast}
        </div>
      )}
      </div>
    </>
  );
}

export default App;
