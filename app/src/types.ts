export type ViewMode = 'workspace' | 'board' | 'parameters' | 'api';

export type BoardColumnId = 'working' | 'needs_you' | 'in_review' | 'ready_to_merge';

export type ReasoningMode = 'toggle' | 'effort' | 'always' | 'none';

export interface ReasoningCapabilitiesDTO {
  supported: boolean;
  mode: ReasoningMode;
  levels: string[];
  default: string;
  source: string;
}

export interface GPUInfoDTO {
  index: number;
  name: string;
  sm_arch: string;
  vram_total_gb: number;
  vram_used_gb: number;
  vram_free_gb: number;
  est_bandwidth_gbs: number;
  l2_cache_mb: number;
  sm_count: number;
}

export interface HardwareProfileDTO {
  os_name: string;
  cpu_cores: number;
  ram_total_gb: number;
  ram_available_gb: number;
  ram_used_gb: number;
  gpus: GPUInfoDTO[];
  primary_gpu: GPUInfoDTO | null;
  wsl_available: boolean;
  wsl_distros: string[];
  wsl_default_distro: string | null;
  wsl_cuda_available: boolean;
}

export interface QuantOptionDTO {
  id: string;
  label: string;
  vram_gb: number;
  ram_gb: number;
  backend_hint: 'ult_native' | 'vllm' | 'both';
  base_b1_tps_3060: number;
  vllm_quant_flag?: string | null;
}

export interface LoadedModelDTO {
  id: string;
  name: string;
  hf_id: string;
  local_path?: string | null;
  quant: string;
  quant_id?: string;
  context_window: number;
  backend: 'ult_native' | 'vllm';
  status: 'loading' | 'loaded' | 'error';
  vram_gb: number;
  ram_gb: number;
  n_attn_layers: number;
  n_kv_heads: number;
  head_dim: number;
  base_b1_tps_3060: number;
  reasoning: ReasoningCapabilitiesDTO;
  endpoint?: string | null;
  loaded_at: number;
  load_message?: string;
  error?: string | null;
}

export interface ModelCatalogItemDTO {
  id: string;
  name: string;
  hf_id: string;
  local_path?: string | null;
  local_exists: boolean;
  architecture: string;
  params_label: string;
  n_attn_layers: number;
  n_kv_heads: number;
  head_dim: number;
  max_context: number;
  default_context: number;
  quants: QuantOptionDTO[];
  reasoning: ReasoningCapabilitiesDTO;
  is_custom?: boolean;
  loaded_state?: LoadedModelDTO | null;
}

export interface VllmConfigDTO {
  enabled: boolean;
  mode: 'auto' | 'external';
  endpoint: string;
  port: number;
  model: string;
  quantization: string;
  max_model_len: number;
  gpu_memory_utilization: number;
  kv_cache_dtype: string;
  enable_prefix_caching: boolean;
  max_num_seqs: number;
  trust_remote_code: boolean;
  wsl_distro?: string | null;
  extra_args: string;
}

export interface VllmStatusDTO {
  platform_mode: 'linux_native' | 'windows_wsl2' | 'windows_no_wsl' | 'external_endpoint';
  wsl_distro: string | null;
  wsl_cuda_available: boolean;
  installed: boolean;
  vllm_version: string | null;
  installing: boolean;
  install_ok: boolean | null;
  running: boolean;
  healthy: boolean;
  endpoint: string;
  served_models: string[];
  last_error: string | null;
  config: VllmConfigDTO;
  recent_logs: string[];
}

export interface ModelCapacityDTO {
  model_id: string;
  display_name: string;
  quant: string;
  context_window: number;
  backend: string;
  weight_vram_gb: number;
  kv_budget_gb: number;
  kv_per_subagent_gb: number;
  max_concurrent_subagents: number;
  recommended_subagents: number;
  est_tps_single: number;
  est_tps_per_agent_rec: number;
  est_tps_per_agent_max: number;
  est_aggregate_tps_max: number;
  reasoning_levels: string[];
}

export interface OrchestratorCapacityDTO {
  hardware_summary: string;
  ram_summary: string;
  gpu_memory_utilization: number;
  kv_cache_dtype: string;
  enable_prefix_caching: boolean;
  max_total_concurrent_subagents: number;
  models: ModelCapacityDTO[];
  is_preview?: boolean;
}

export interface BoardMessageDTO {
  id: string;
  session_id: string;
  channel: string;
  sender: string;
  sender_role: string;
  sender_model: string;
  mentions: string[];
  to_handle?: string | null;
  kind: string;
  content: string;
  timestamp: number;
}

export interface OrchestratorTaskDTO {
  id: string;
  title: string;
  description: string;
  role: string;
  handle: string;
  model_id: string;
  reasoning_level: string;
  depends_on: string[];
  owned_files: string[];
  acceptance_criteria: string[];
  status: 'queued' | 'working' | 'in_review' | 'needs_you' | 'done' | 'failed';
  summary: string;
  artifacts: string[];
  created_at: number;
  updated_at: number;
}

export interface SubagentToolCallDTO {
  id: string;
  tool: string;
  args: Record<string, unknown>;
  ok: boolean;
  result: string;
  timestamp: number;
}

export interface SubagentStateDTO {
  handle: string;
  role: string;
  task_id: string;
  model_id: string;
  reasoning_level: string;
  status: 'idle' | 'thinking' | 'working' | 'waiting_reply' | 'reviewing' | 'done' | 'failed';
  live_thought: string;
  live_output: string;
  tps: number;
  context_tokens: number;
  max_context: number;
  tool_calls: SubagentToolCallDTO[];
  inbox_count: number;
  updated_at: number;
}

export interface OrchestratorSessionDTO {
  id: string;
  goal: string;
  goal_enabled: boolean;
  max_rounds: number;
  current_round: number;
  status: 'planning' | 'running' | 'verifying' | 'achieved' | 'stopped' | 'failed';
  acceptance_criteria: Array<{ text: string; met: boolean }>;
  tasks: OrchestratorTaskDTO[];
  subagents: SubagentStateDTO[];
  messages: BoardMessageDTO[];
  aggregate_tps: number;
  final_summary: string;
  created_at: number;
  updated_at: number;
}

export interface OrchestratorStatusDTO {
  enabled: boolean;
  goal_enabled: boolean;
  vllm_endpoint: string | null;
  capacity: OrchestratorCapacityDTO | Record<string, never>;
  session: OrchestratorSessionDTO | null;
}

export interface ApiKeyRecordDTO {
  id: string;
  name: string;
  prefix: string;
  allowed_models: string[];
  rate_limit_rpm: number;
  created_at: number;
  last_used_at?: number | null;
  request_count: number;
  revoked: boolean;
}

export interface ApiKeysStateDTO {
  ok: boolean;
  base_url: string;
  require_auth: boolean;
  allow_lan: boolean;
  loaded_models: string[];
  keys: ApiKeyRecordDTO[];
}

export interface TaskCard {
  id: string;
  project_id: string;
  column: BoardColumnId;
  source: 'thread' | 'subagent' | 'manual';
  title: string;
  description: string;
  branch: string;
  subagent_id?: string | null;
  model: string;
  status_label: string;
  status_tone: 'danger' | 'progress' | 'warning' | 'success';
  created_at: number;
  updated_at: number;
}

export interface WorkspaceToolCallDTO {
  tool: string;
  args: Record<string, unknown>;
  ok: boolean;
  result: string;
}

export interface ThreadTurn {
  id: string;
  role: 'user' | 'assistant' | 'system';
  text: string;
  thought?: string;
  toolCalls?: WorkspaceToolCallDTO[];
  modelId?: string;
  reasoningLevel?: string;
  tps?: number;
  tokens?: number;
  runStatus?: 'running' | 'complete' | 'error';
  requiresVllmAction?: boolean;
  timestamp: number;
}

export interface WorkspaceThreadDTO {
  id: string;
  title: string;
  model_id: string;
  reasoning_level: string;
  turns: ThreadTurn[];
  created_at: number;
  updated_at: number;
}

export interface GitStatusDTO {
  ok: boolean;
  cwd: string;
  repo: string;
  branch: string;
  dirty_count: number;
  files: string[];
}

export interface UsageStatsDTO {
  total_turns: number;
  total_tokens: number;
  subagents_spawned: number;
  commits_created: number;
}

export interface UltStateDTO {
  tasks: TaskCard[];
  threads: WorkspaceThreadDTO[];
  artifacts: Array<{ id: string; title: string; summary: string; content: string; updated_at: number }>;
  usage: UsageStatsDTO;
  orchestrator?: OrchestratorStatusDTO;
}
