import { useCallback, useEffect, useState } from 'react';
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
} from './types';
import { ApiGatewayView } from './components/ApiGatewayView';
import { BoardView } from './components/BoardView';
import { ParametersView } from './components/ParametersView';
import { TopNavBar } from './components/TopNavBar';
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

export function App() {
  const [view, setView] = useState<ViewMode>('workspace');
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

  const showToast = useCallback((msg: string) => {
    setToast(msg);
  }, []);

  useEffect(() => {
    if (!toast) return;
    const t = window.setTimeout(() => setToast(null), 3500);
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
    refreshAll();
  }, [refreshAll]);

  // Live backend events WebSocket (vLLM install logs, model load changes, board sync)
  useEffect(() => {
    const ws = new WebSocket(`${WS_BASE}/ws/events`);
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data) as { type: string; data: unknown };
        if (msg.type === 'vllm_log') {
          const line = (msg.data as { line?: string }).line;
          if (line) setVllmLogs((prev) => [...prev.slice(-200), line]);
        } else if (msg.type === 'models_changed' || msg.type === 'vllm_status_changed') {
          refreshAll();
        } else if (msg.type === 'state_sync') {
          setState(msg.data as UltStateDTO);
        }
      } catch {
        // ignore
      }
    };
    return () => ws.close();
  }, [refreshAll]);

  // Live Orchestrator WebSocket (Shared Message Board + Subagent live streaming)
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
            return {
              ...prev,
              session: { ...prev.session, messages: [...prev.session.messages, bm] },
            };
          });
        } else if (msg.type === 'subagent_update') {
          const sub = msg.data as SubagentStateDTO;
          setOrchestrator((prev) => {
            if (!prev.session) return prev;
            const exists = prev.session.subagents.some((s) => s.handle === sub.handle);
            const nextSubs = exists
              ? prev.session.subagents.map((s) => (s.handle === sub.handle ? sub : s))
              : [...prev.session.subagents, sub];
            return {
              ...prev,
              session: { ...prev.session, subagents: nextSubs },
            };
          });
        }
      } catch {
        // ignore
      }
    };
    return () => ws.close();
  }, []);

  return (
    <div style={{ minHeight: '100vh', background: 'var(--bg-deep)', color: 'var(--b-text)' }}>
      <TopNavBar
        activeView={view}
        onNavigate={setView}
        gitStatus={gitStatus}
        loadedCount={loadedModels.length}
        vllmStatus={vllmStatus}
        orchestrator={orchestrator}
      />

      {view === 'workspace' && (
        <WorkspaceView
          loadedModels={loadedModels}
          orchestrator={orchestrator}
          onNavigate={setView}
          onRefreshAll={refreshAll}
          onToast={showToast}
        />
      )}

      {view === 'board' && (
        <BoardView
          tasks={state.tasks}
          usage={state.usage}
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

      {toast && (
        <div
          role="status"
          style={{
            position: 'fixed',
            right: 20,
            bottom: 20,
            background: '#16161D',
            border: '1px solid var(--indigo-500)',
            color: 'var(--b-text)',
            padding: '9px 14px',
            borderRadius: 8,
            fontSize: 12.5,
            zIndex: 100,
          }}
        >
          {toast}
        </div>
      )}
    </div>
  );
}

export default App;
