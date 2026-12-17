import type {
  ApiKeyRecordDTO,
  ApiKeysStateDTO,
  GitStatusDTO,
  HardwareProfileDTO,
  LoadedModelDTO,
  ModelCatalogItemDTO,
  OrchestratorCapacityDTO,
  OrchestratorStatusDTO,
  TaskCard,
  UltStateDTO,
  VllmConfigDTO,
  VllmStatusDTO,
  WorkspaceThreadDTO,
} from '../types';

export const API_PORT = 8765;

function resolveApiBase(): string {
  if (typeof window !== 'undefined') {
    const loc = window.location;
    if (loc.port === String(API_PORT)) {
      return `${loc.protocol}//${loc.host}`;
    }
    if (loc.protocol === 'http:' || loc.protocol === 'https:') {
      return `http://127.0.0.1:${API_PORT}`;
    }
  }
  return `http://127.0.0.1:${API_PORT}`;
}

export const API_BASE = resolveApiBase();
export const WS_BASE = API_BASE.replace(/^http/, 'ws');

async function reqJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = (await res.json()) as { detail?: string; error?: string };
      detail = body.detail || body.error || detail;
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export const ultApi = {
  health: () => reqJson<{ ok: boolean; service: string; workspace: string }>('/api/health'),
  getHardware: () => reqJson<HardwareProfileDTO>('/api/hardware'),
  getGitStatus: () => reqJson<GitStatusDTO>('/api/git/status'),
  getState: () => reqJson<UltStateDTO>('/api/state'),

  // Models & Real Reasoning Introspection
  getModelCatalog: () => reqJson<{ models: ModelCatalogItemDTO[] }>('/api/models/catalog'),
  getLoadedModels: () => reqJson<{ models: LoadedModelDTO[] }>('/api/models/loaded'),
  addCustomModel: (body: {
    name: string;
    hf_id: string;
    local_path?: string;
    vram_gb?: number;
    max_context?: number;
  }) =>
    reqJson<{ ok: boolean; model: ModelCatalogItemDTO }>('/api/models/custom', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  loadModel: (body: {
    model_id: string;
    quant_id?: string;
    context_window?: number;
    backend?: 'ult_native' | 'vllm';
    endpoint?: string;
    eager_init?: boolean;
  }) =>
    reqJson<{ ok: boolean; model: LoadedModelDTO }>('/api/models/load', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  unloadModel: (modelId: string) =>
    reqJson<{ ok: boolean }>(`/api/models/${encodeURIComponent(modelId)}/unload`, {
      method: 'POST',
    }),

  // OpenAI-Compatible API Gateway & Keys
  getApiKeys: () => reqJson<ApiKeysStateDTO>('/api/keys'),
  createApiKey: (body: { name: string; allowed_models: string[]; rate_limit_rpm: number }) =>
    reqJson<{ ok: boolean; api_key: string; record: ApiKeyRecordDTO }>('/api/keys', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  revokeApiKey: (keyId: string) =>
    reqJson<{ ok: boolean }>(`/api/keys/${encodeURIComponent(keyId)}/revoke`, { method: 'POST' }),
  deleteApiKey: (keyId: string) =>
    reqJson<{ ok: boolean }>(`/api/keys/${encodeURIComponent(keyId)}`, { method: 'DELETE' }),
  updateApiKeySettings: (require_auth: boolean) =>
    reqJson<{ ok: boolean; require_auth: boolean }>('/api/keys/settings', {
      method: 'POST',
      body: JSON.stringify({ require_auth }),
    }),

  // Automatic vLLM Setup & Lifecycle
  getVllmStatus: () => reqJson<VllmStatusDTO>('/api/vllm/status'),
  updateVllmConfig: (patch: Partial<VllmConfigDTO>) =>
    reqJson<{ ok: boolean; config: VllmConfigDTO }>('/api/vllm/config', {
      method: 'POST',
      body: JSON.stringify(patch),
    }),
  setupVllm: () =>
    reqJson<{ ok: boolean; status?: string; error?: string }>('/api/vllm/setup', {
      method: 'POST',
    }),
  startVllm: (patch?: Partial<VllmConfigDTO>) =>
    reqJson<{ ok: boolean; status?: string; endpoint?: string; served_models?: string[]; error?: string }>(
      '/api/vllm/start',
      {
        method: 'POST',
        body: JSON.stringify(patch ?? {}),
      }
    ),
  stopVllm: () => reqJson<{ ok: boolean }>('/api/vllm/stop', { method: 'POST' }),

  // Rebuilt Multi-Agent Orchestrator
  getOrchestratorStatus: () => reqJson<OrchestratorStatusDTO>('/api/orchestrator/status'),
  getOrchestratorCapacity: () => reqJson<OrchestratorCapacityDTO>('/api/orchestrator/capacity'),
  enableOrchestrator: () =>
    reqJson<{
      ok: boolean;
      enabled?: boolean;
      goal_enabled?: boolean;
      requires_vllm?: boolean;
      capacity?: OrchestratorCapacityDTO;
      message: string;
    }>('/api/orchestrator/enable', { method: 'POST' }),
  disableOrchestrator: () =>
    reqJson<{ ok: boolean; enabled: boolean }>('/api/orchestrator/disable', { method: 'POST' }),
  runOrchestratorGoal: (body: { goal: string; coordinator_model_id?: string; max_rounds?: number }) =>
    reqJson<{ ok: boolean; error?: string; session?: unknown }>('/api/orchestrator/run', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  stopOrchestrator: () => reqJson<{ ok: boolean }>('/api/orchestrator/stop', { method: 'POST' }),
  postOrchestratorMessage: (body: { content: string; channel?: string; mentions?: string[] }) =>
    reqJson<{ ok: boolean; error?: string }>('/api/orchestrator/message', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  // Board Tasks & Workspace Harness
  createTask: (body: { title: string; description?: string; branch?: string; column?: string; model?: string }) =>
    reqJson<{ ok: boolean; task: TaskCard }>('/api/tasks', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  moveTask: (taskId: string, column: string) =>
    reqJson<{ ok: boolean; task: TaskCard }>(`/api/tasks/${encodeURIComponent(taskId)}/move`, {
      method: 'POST',
      body: JSON.stringify({ column }),
    }),
  deleteTask: (taskId: string) =>
    reqJson<{ ok: boolean }>(`/api/tasks/${encodeURIComponent(taskId)}/delete`, {
      method: 'POST',
    }),
  saveThread: (thread: WorkspaceThreadDTO) =>
    reqJson<{ ok: boolean; thread: WorkspaceThreadDTO }>('/api/threads/save', {
      method: 'POST',
      body: JSON.stringify(thread),
    }),
  listFiles: (path = '.') =>
    reqJson<{ ok: boolean; path: string; entries: Array<{ name: string; is_dir: boolean; path: string }> }>(
      `/api/harness/fs/list?path=${encodeURIComponent(path)}`
    ),
  readFile: (path: string) =>
    reqJson<{ ok: boolean; path: string; content: string }>(
      `/api/harness/fs/read?path=${encodeURIComponent(path)}`
    ),
  runTerminal: (command: string) =>
    reqJson<{ ok: boolean; returncode?: number; output?: string; error?: string }>('/api/harness/terminal', {
      method: 'POST',
      body: JSON.stringify({ command }),
    }),
};
