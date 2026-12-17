import { useEffect, useState } from 'react';
import {
  CheckCircle2,
  Download,
  HardDrive,
  Loader2,
  Network,
  Play,
  Plus,
  RefreshCw,
  Server,
  Square,
  Terminal,
  Trash2,
} from 'lucide-react';
import { ultApi } from '../lib/api';
import type {
  HardwareProfileDTO,
  ModelCatalogItemDTO,
  OrchestratorCapacityDTO,
  VllmConfigDTO,
  VllmStatusDTO,
} from '../types';

const CONTEXT_PRESETS = [4096, 8192, 16384, 32768, 65536, 131072];

interface ParametersViewProps {
  hardware: HardwareProfileDTO | null;
  catalog: ModelCatalogItemDTO[];
  vllmStatus: VllmStatusDTO | null;
  vllmLogs: string[];
  capacity: OrchestratorCapacityDTO | null;
  onRefreshAll: () => Promise<void>;
  onToast: (msg: string) => void;
}

export function ParametersView({
  hardware,
  catalog,
  vllmStatus,
  vllmLogs,
  capacity,
  onRefreshAll,
  onToast,
}: ParametersViewProps) {
  const [selectedQuants, setSelectedQuants] = useState<Record<string, string>>({});
  const [selectedContexts, setSelectedContexts] = useState<Record<string, number>>({});
  const [selectedBackends, setSelectedBackends] = useState<Record<string, 'ult_native' | 'vllm'>>({});
  const [busyModelId, setBusyModelId] = useState<string | null>(null);

  const [vllmDraft, setVllmDraft] = useState<Partial<VllmConfigDTO>>({});
  const [vllmBusy, setVllmBusy] = useState(false);

  const [showCustomForm, setShowCustomForm] = useState(false);
  const [customName, setCustomName] = useState('');
  const [customHfId, setCustomHfId] = useState('');
  const [customPath, setCustomPath] = useState('');
  const [customVram, setCustomVram] = useState('4.0');

  useEffect(() => {
    if (vllmStatus?.config) {
      setVllmDraft((prev) => ({ ...vllmStatus.config, ...prev }));
    }
  }, [vllmStatus]);

  const gpu = hardware?.primary_gpu ?? null;
  const activeLogs = vllmLogs.length > 0 ? vllmLogs : vllmStatus?.recent_logs ?? [];

  const handleLoadModel = async (item: ModelCatalogItemDTO) => {
    setBusyModelId(item.id);
    try {
      const quantId = selectedQuants[item.id] ?? item.quants[0]?.id;
      const ctx = selectedContexts[item.id] ?? item.default_context;
      const backend =
        selectedBackends[item.id] ??
        (item.quants.find((q) => q.id === quantId)?.backend_hint === 'vllm' ? 'vllm' : 'ult_native');
      await ultApi.loadModel({
        model_id: item.id,
        quant_id: quantId,
        context_window: ctx,
        backend,
        endpoint: backend === 'vllm' ? vllmStatus?.endpoint : undefined,
        eager_init: backend === 'ult_native',
      });
      await onRefreshAll();
      onToast(`Loaded ${item.name} (${ctx / 1024}K ctx)`);
    } catch (e) {
      onToast(`Load failed: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setBusyModelId(null);
    }
  };

  const handleUnloadModel = async (item: ModelCatalogItemDTO) => {
    setBusyModelId(item.id);
    try {
      await ultApi.unloadModel(item.id);
      await onRefreshAll();
      onToast(`Unloaded ${item.name}`);
    } finally {
      setBusyModelId(null);
    }
  };

  const handleAddCustom = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!customName.trim() || !customHfId.trim()) return;
    try {
      await ultApi.addCustomModel({
        name: customName.trim(),
        hf_id: customHfId.trim(),
        local_path: customPath.trim() || undefined,
        vram_gb: parseFloat(customVram) || 4.0,
      });
      setCustomName('');
      setCustomHfId('');
      setCustomPath('');
      setShowCustomForm(false);
      await onRefreshAll();
      onToast('Registered custom model');
    } catch (err) {
      onToast(`Error: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  return (
    <div className="t3-page">
      <div className="t3-page-inner">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', gap: 12 }}>
          <div>
            <h1 className="t3-page-title">Parameters</h1>
            <p className="t3-page-sub">
              Configure local models, quantization, context windows, and automated vLLM serving.
            </p>
          </div>
          <button type="button" className="t3-btn" onClick={() => void onRefreshAll()}>
            <RefreshCw size={13} />
            <span>Refresh</span>
          </button>
        </div>

        {/* Hardware Strip */}
        <section className="t3-card">
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: 16 }}>
            <div>
              <div style={{ fontSize: 11, color: 'var(--fg-muted)', marginBottom: 4 }}>GPU</div>
              <div style={{ fontWeight: 600, fontFamily: 'var(--font-mono)', fontSize: 13.5 }}>
                {gpu ? gpu.name : 'CPU Only'}
              </div>
              <div style={{ fontSize: 11.5, color: 'var(--fg-subtle)', fontFamily: 'var(--font-mono)' }}>
                {gpu ? `${gpu.sm_arch} · ${gpu.est_bandwidth_gbs} GB/s · ${gpu.l2_cache_mb}MB L2` : 'No CUDA'}
              </div>
            </div>

            <div>
              <div style={{ fontSize: 11, color: 'var(--fg-muted)', marginBottom: 4 }}>VRAM</div>
              <div style={{ fontWeight: 600, fontFamily: 'var(--font-mono)', fontSize: 13.5 }}>
                {gpu ? `${gpu.vram_used_gb.toFixed(1)} / ${gpu.vram_total_gb.toFixed(1)} GiB` : '—'}
              </div>
              <div style={{ fontSize: 11.5, color: 'var(--fg-subtle)' }}>
                {gpu ? `${gpu.vram_free_gb.toFixed(1)} GiB free` : '—'}
              </div>
            </div>

            <div>
              <div style={{ fontSize: 11, color: 'var(--fg-muted)', marginBottom: 4 }}>Host RAM</div>
              <div style={{ fontWeight: 600, fontFamily: 'var(--font-mono)', fontSize: 13.5 }}>
                {hardware ? `${hardware.ram_used_gb.toFixed(1)} / ${hardware.ram_total_gb.toFixed(1)} GiB` : '—'}
              </div>
              <div style={{ fontSize: 11.5, color: 'var(--fg-subtle)' }}>
                {hardware ? `${hardware.ram_available_gb.toFixed(1)} GiB available` : '—'}
              </div>
            </div>

            <div>
              <div style={{ fontSize: 11, color: 'var(--fg-muted)', marginBottom: 4 }}>vLLM Environment</div>
              <div style={{ fontWeight: 600, fontFamily: 'var(--font-mono)', fontSize: 13.5 }}>
                {vllmStatus?.platform_mode === 'windows_wsl2'
                  ? `WSL2 (${vllmStatus.wsl_distro || 'Ubuntu'})`
                  : vllmStatus?.platform_mode === 'linux_native'
                    ? 'Linux Native'
                    : vllmStatus?.platform_mode === 'external_endpoint'
                      ? 'External URL'
                      : 'WSL2 Required'}
              </div>
              <div style={{ fontSize: 11.5, color: 'var(--fg-subtle)' }}>
                {vllmStatus?.installed ? `vLLM ${vllmStatus.vllm_version || 'installed'}` : 'Not installed'}
              </div>
            </div>
          </div>
        </section>

        {/* Local Models */}
        <section className="t3-card" style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12 }}>
            <div>
              <div style={{ fontWeight: 600, fontSize: 14.5, display: 'flex', alignItems: 'center', gap: 7 }}>
                <HardDrive size={15} />
                <span>Models</span>
              </div>
              <p style={{ margin: '2px 0 0', fontSize: 12.5, color: 'var(--fg-muted)' }}>
                Only models loaded here appear in the Workspace model picker, with their true detected reasoning levels.
              </p>
            </div>
            <button type="button" className="t3-btn" onClick={() => setShowCustomForm((v) => !v)}>
              <Plus size={13} />
              <span>Add Custom</span>
            </button>
          </div>

          {showCustomForm && (
            <form onSubmit={handleAddCustom} className="t3-card" style={{ background: 'var(--bg)', display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 10 }}>
                <div className="t3-field">
                  <label>Name</label>
                  <input className="t3-input" value={customName} onChange={(e) => setCustomName(e.target.value)} placeholder="Qwen3.8-Flash" required />
                </div>
                <div className="t3-field">
                  <label>HuggingFace Repo ID</label>
                  <input className="t3-input" value={customHfId} onChange={(e) => setCustomHfId(e.target.value)} placeholder="org/model" required />
                </div>
                <div className="t3-field">
                  <label>Local Path (optional)</label>
                  <input className="t3-input" value={customPath} onChange={(e) => setCustomPath(e.target.value)} placeholder="E:\models\..." />
                </div>
                <div className="t3-field">
                  <label>Est. VRAM (GiB)</label>
                  <input className="t3-input" type="number" step="0.5" value={customVram} onChange={(e) => setCustomVram(e.target.value)} />
                </div>
              </div>
              <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8 }}>
                <button type="button" className="t3-btn" onClick={() => setShowCustomForm(false)}>Cancel</button>
                <button type="submit" className="t3-btn t3-btn-primary">Register</button>
              </div>
            </form>
          )}

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(300px, 1fr))', gap: 12 }}>
            {catalog.map((item) => {
              const isLoaded = item.loaded_state?.status === 'loaded';
              const qId = selectedQuants[item.id] ?? item.quants[0]?.id ?? '';
              const qObj = item.quants.find((q) => q.id === qId) ?? item.quants[0];
              const ctx = selectedContexts[item.id] ?? item.loaded_state?.context_window ?? item.default_context;
              const backend =
                selectedBackends[item.id] ??
                item.loaded_state?.backend ??
                (qObj?.backend_hint === 'vllm' ? 'vllm' : 'ult_native');
              const isBusy = busyModelId === item.id;

              const reasoningLabel =
                item.reasoning.mode === 'toggle'
                  ? 'Off / Thinking'
                  : item.reasoning.mode === 'effort'
                    ? item.reasoning.levels.join(' / ')
                    : item.reasoning.mode === 'always'
                      ? 'Always Thinking'
                      : 'No Native Thinking';

              return (
                <div
                  key={item.id}
                  className="t3-card"
                  style={{
                    background: 'var(--bg)',
                    padding: 15,
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 11,
                    borderColor: isLoaded ? 'color-mix(in srgb, var(--green) 40%, transparent)' : undefined,
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 8 }}>
                    <div>
                      <div style={{ fontWeight: 600, fontSize: 13.5 }}>{item.name}</div>
                      <div style={{ fontSize: 11, fontFamily: 'var(--font-mono)', color: 'var(--fg-subtle)' }}>
                        {item.hf_id}
                      </div>
                    </div>
                    <span className={`t3-pill ${isLoaded ? 'green' : ''}`}>
                      {isLoaded ? <><CheckCircle2 size={10} /><span>Loaded</span></> : item.local_exists ? 'On Disk' : 'Remote'}
                    </span>
                  </div>

                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                    <span className="t3-pill">{item.params_label}</span>
                    <span className={`t3-pill ${item.reasoning.supported ? 'blue' : ''}`}>Reasoning: {reasoningLabel}</span>
                  </div>

                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
                    <div className="t3-field">
                      <label>Quant</label>
                      <select
                        className="t3-select"
                        value={qId}
                        disabled={isLoaded}
                        onChange={(e) => setSelectedQuants((p) => ({ ...p, [item.id]: e.target.value }))}
                      >
                        {item.quants.map((q) => (
                          <option key={q.id} value={q.id}>{q.label}</option>
                        ))}
                      </select>
                    </div>
                    <div className="t3-field">
                      <label>Context</label>
                      <select
                        className="t3-select"
                        value={ctx}
                        disabled={isLoaded}
                        onChange={(e) => setSelectedContexts((p) => ({ ...p, [item.id]: Number(e.target.value) }))}
                      >
                        {CONTEXT_PRESETS.filter((c) => c <= item.max_context).map((c) => (
                          <option key={c} value={c}>{c / 1024}K</option>
                        ))}
                      </select>
                    </div>
                  </div>

                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, paddingTop: 6, borderTop: '1px solid var(--border)' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 11, fontFamily: 'var(--font-mono)', color: 'var(--fg-muted)' }}>
                      <span>{qObj?.vram_gb.toFixed(1)}G VRAM</span>
                      <select
                        className="t3-select"
                        style={{ height: 24, width: 'auto', fontSize: 11, padding: '0 6px' }}
                        value={backend}
                        disabled={isLoaded}
                        onChange={(e) =>
                          setSelectedBackends((p) => ({ ...p, [item.id]: e.target.value as 'ult_native' | 'vllm' }))
                        }
                      >
                        <option value="ult_native">ult Native</option>
                        <option value="vllm">vLLM</option>
                      </select>
                    </div>

                    {isLoaded ? (
                      <button type="button" className="t3-btn t3-btn-danger" style={{ height: 28 }} disabled={isBusy} onClick={() => void handleUnloadModel(item)}>
                        {isBusy ? <Loader2 size={12} className="spin" /> : <Trash2 size={12} />}
                        <span>Unload</span>
                      </button>
                    ) : (
                      <button type="button" className="t3-btn t3-btn-primary" style={{ height: 28 }} disabled={isBusy} onClick={() => void handleLoadModel(item)}>
                        {isBusy ? <Loader2 size={12} className="spin" /> : <Play size={12} />}
                        <span>Load</span>
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </section>

        {/* Automatic vLLM Setup */}
        <section className="t3-card" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
            <div>
              <div style={{ fontWeight: 600, fontSize: 14.5, display: 'flex', alignItems: 'center', gap: 8 }}>
                <Server size={15} />
                <span>Automatic vLLM Server</span>
                <span className={`t3-pill ${vllmStatus?.healthy ? 'green' : ''}`}>
                  {vllmStatus?.healthy ? 'Healthy' : vllmStatus?.running ? 'Starting...' : 'Stopped'}
                </span>
              </div>
              <p style={{ margin: '2px 0 0', fontSize: 12.5, color: 'var(--fg-muted)' }}>
                Required for <code>/orchestrator</code> parallel multi-agent swarms. Auto-installs on Linux or Windows WSL2 CUDA, or connects to an external vLLM URL.
              </p>
            </div>

            <div style={{ display: 'flex', gap: 8 }}>
              <button
                type="button"
                className="t3-btn"
                disabled={vllmBusy || Boolean(vllmStatus?.installing)}
                onClick={async () => {
                  setVllmBusy(true);
                  try {
                    const r = await ultApi.setupVllm();
                    onToast(r.ok ? 'vLLM auto-install started' : r.error || 'Setup failed');
                    await onRefreshAll();
                  } finally {
                    setVllmBusy(false);
                  }
                }}
              >
                {vllmStatus?.installing ? <Loader2 size={12} className="spin" /> : <Download size={12} />}
                <span>{vllmStatus?.installed ? 'Update vLLM' : 'Auto-Install vLLM'}</span>
              </button>

              {vllmStatus?.running ? (
                <button
                  type="button"
                  className="t3-btn t3-btn-danger"
                  disabled={vllmBusy}
                  onClick={async () => {
                    setVllmBusy(true);
                    try {
                      await ultApi.stopVllm();
                      await onRefreshAll();
                      onToast('Stopped vLLM');
                    } finally {
                      setVllmBusy(false);
                    }
                  }}
                >
                  <Square size={12} />
                  <span>Stop</span>
                </button>
              ) : (
                <button
                  type="button"
                  className="t3-btn t3-btn-primary"
                  disabled={vllmBusy}
                  onClick={async () => {
                    setVllmBusy(true);
                    try {
                      const r = await ultApi.startVllm(vllmDraft);
                      onToast(r.ok ? `vLLM starting on ${r.endpoint}` : r.error || 'Failed to start');
                      await onRefreshAll();
                    } finally {
                      setVllmBusy(false);
                    }
                  }}
                >
                  <Play size={12} />
                  <span>Start vLLM</span>
                </button>
              )}
            </div>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: 10 }}>
            <div className="t3-field">
              <label>Mode</label>
              <select
                className="t3-select"
                value={vllmDraft.mode ?? 'auto'}
                onChange={(e) => setVllmDraft((p) => ({ ...p, mode: e.target.value as 'auto' | 'external' }))}
              >
                <option value="auto">Managed Local (Linux / WSL2)</option>
                <option value="external">External vLLM Endpoint</option>
              </select>
            </div>

            {vllmDraft.mode === 'external' ? (
              <div className="t3-field" style={{ gridColumn: 'span 3' }}>
                <label>External Endpoint URL</label>
                <input
                  className="t3-input"
                  value={vllmDraft.endpoint ?? 'http://127.0.0.1:8000'}
                  onChange={(e) => setVllmDraft((p) => ({ ...p, endpoint: e.target.value }))}
                />
              </div>
            ) : (
              <>
                <div className="t3-field">
                  <label>Model</label>
                  <input
                    className="t3-input"
                    value={vllmDraft.model ?? 'LiquidAI/LFM3-1.7B'}
                    onChange={(e) => setVllmDraft((p) => ({ ...p, model: e.target.value }))}
                  />
                </div>
                <div className="t3-field">
                  <label>Max Context</label>
                  <select
                    className="t3-select"
                    value={vllmDraft.max_model_len ?? 32768}
                    onChange={(e) => setVllmDraft((p) => ({ ...p, max_model_len: Number(e.target.value) }))}
                  >
                    {CONTEXT_PRESETS.map((c) => (
                      <option key={c} value={c}>{c / 1024}K</option>
                    ))}
                  </select>
                </div>
                <div className="t3-field">
                  <label>KV Dtype</label>
                  <select
                    className="t3-select"
                    value={vllmDraft.kv_cache_dtype ?? 'fp8'}
                    onChange={(e) => setVllmDraft((p) => ({ ...p, kv_cache_dtype: e.target.value }))}
                  >
                    <option value="fp8">FP8 (2× concurrency)</option>
                    <option value="auto">Auto (FP16)</option>
                  </select>
                </div>
              </>
            )}

            <div className="t3-field">
              <label>Quantization</label>
              <select
                className="t3-select"
                value={vllmDraft.quantization ?? ''}
                onChange={(e) => setVllmDraft((p) => ({ ...p, quantization: e.target.value }))}
              >
                <option value="">Auto</option>
                <option value="fp8">fp8</option>
                <option value="awq">awq</option>
                <option value="gptq">gptq</option>
                <option value="bitsandbytes">bitsandbytes</option>
              </select>
            </div>

            <div className="t3-field">
              <label>GPU Util ({Math.round((vllmDraft.gpu_memory_utilization ?? 0.88) * 100)}%)</label>
              <input
                type="range"
                min="0.50"
                max="0.95"
                step="0.01"
                value={vllmDraft.gpu_memory_utilization ?? 0.88}
                onChange={(e) => setVllmDraft((p) => ({ ...p, gpu_memory_utilization: parseFloat(e.target.value) }))}
              />
            </div>

            <div className="t3-field">
              <label>Max Seqs</label>
              <input
                className="t3-input"
                type="number"
                value={vllmDraft.max_num_seqs ?? 32}
                onChange={(e) => setVllmDraft((p) => ({ ...p, max_num_seqs: Number(e.target.value) }))}
              />
            </div>

            <div className="t3-field">
              <label>Port &amp; Prefix Cache</label>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <input
                  className="t3-input"
                  style={{ width: 84 }}
                  type="number"
                  value={vllmDraft.port ?? 8000}
                  onChange={(e) => setVllmDraft((p) => ({ ...p, port: Number(e.target.value) }))}
                />
                <label style={{ display: 'inline-flex', alignItems: 'center', gap: 5, fontSize: 12 }}>
                  <input
                    type="checkbox"
                    checked={Boolean(vllmDraft.enable_prefix_caching ?? true)}
                    onChange={(e) => setVllmDraft((p) => ({ ...p, enable_prefix_caching: e.target.checked }))}
                  />
                  <span>Prefix</span>
                </label>
              </div>
            </div>
          </div>

          {activeLogs.length > 0 && (
            <div>
              <div style={{ fontSize: 11.5, color: 'var(--fg-muted)', display: 'flex', alignItems: 'center', gap: 6, marginBottom: 6 }}>
                <Terminal size={12} />
                <span>vLLM Logs</span>
              </div>
              <pre className="t3-log" style={{ margin: 0 }}>{activeLogs.join('\n')}</pre>
            </div>
          )}
        </section>

        {/* Orchestrator Capacity Forecast */}
        {capacity && (
          <section className="t3-card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
              <div style={{ fontWeight: 600, fontSize: 14, display: 'flex', alignItems: 'center', gap: 7 }}>
                <Network size={14} />
                <span>Calculated `/orchestrator` Subagent Capacity</span>
              </div>
              <span className="t3-pill blue">Up to {capacity.max_total_concurrent_subagents} concurrent subagents</span>
            </div>

            <table className="t3-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Quant</th>
                  <th>Context</th>
                  <th>Max Subagents</th>
                  <th>Speed / Subagent</th>
                  <th>Aggregate</th>
                </tr>
              </thead>
              <tbody>
                {capacity.models.map((m) => (
                  <tr key={m.model_id}>
                    <td style={{ fontWeight: 500, color: 'var(--fg)' }}>{m.display_name}</td>
                    <td style={{ fontFamily: 'var(--font-mono)', fontSize: 11.5 }}>{m.quant}</td>
                    <td style={{ fontFamily: 'var(--font-mono)' }}>{m.context_window / 1024}K</td>
                    <td style={{ fontWeight: 600, color: 'var(--fg)' }}>{m.max_concurrent_subagents}</td>
                    <td style={{ fontFamily: 'var(--font-mono)' }}>{m.est_tps_per_agent_rec} → {m.est_tps_per_agent_max} tok/s</td>
                    <td style={{ fontFamily: 'var(--font-mono)', color: 'var(--green)' }}>{m.est_aggregate_tps_max} tok/s</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        )}
      </div>
    </div>
  );
}
