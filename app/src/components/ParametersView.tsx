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
  Zap,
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

function RadialGauge({ pct, color, label, value }: { pct: number; color: string; label: string; value: string }) {
  const r = 24;
  const circ = 2 * Math.PI * r;
  const clamped = Math.max(0, Math.min(100, pct));
  const offset = circ - (clamped / 100) * circ;
  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
      <svg width="60" height="60" viewBox="0 0 60 60" style={{ flexShrink: 0 }}>
        <circle cx="30" cy="30" r={r} fill="none" stroke="rgba(148,180,255,0.14)" strokeWidth="5" />
        <circle
          cx="30"
          cy="30"
          r={r}
          fill="none"
          stroke={color}
          strokeWidth="5"
          strokeLinecap="round"
          strokeDasharray={circ}
          strokeDashoffset={offset}
          transform="rotate(-90 30 30)"
        />
        <text
          x="30"
          y="33"
          textAnchor="middle"
          fill="var(--fg)"
          fontSize="11"
          fontFamily="var(--font-mono)"
          fontWeight="600"
        >
          {Math.round(clamped)}%
        </text>
      </svg>
      <div style={{ minWidth: 0 }}>
        <div style={{ fontSize: 11, textTransform: 'uppercase', letterSpacing: '0.06em', color: 'var(--fg-muted)' }}>
          {label}
        </div>
        <div style={{ fontSize: 15, fontWeight: 600, fontFamily: 'var(--font-mono)', color: 'var(--fg)', marginTop: 2 }}>
          {value}
        </div>
      </div>
    </div>
  );
}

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
  const vramPct = gpu && gpu.vram_total_gb > 0 ? (gpu.vram_used_gb / gpu.vram_total_gb) * 100 : 0;
  const ramPct = hardware && hardware.ram_total_gb > 0 ? (hardware.ram_used_gb / hardware.ram_total_gb) * 100 : 0;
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
        {/* Header */}
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', gap: 12 }}>
          <div>
            <h1 className="t3-page-title">Parameters &amp; Compute Studio</h1>
            <p className="t3-page-sub">
              Load local models into VRAM/RAM, tune context windows &amp; quants, and provision vLLM automatically.
            </p>
          </div>
          <button type="button" className="t3-btn" onClick={() => void onRefreshAll()}>
            <RefreshCw size={13} />
            <span>Sync Hardware</span>
          </button>
        </div>

        {/* Dribbble Bento Telemetry Hero */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(230px, 1fr))', gap: 14 }}>
          <div className="t3-card">
            <RadialGauge
              pct={vramPct}
              color="#3b82f6"
              label="GPU VRAM"
              value={gpu ? `${gpu.vram_used_gb.toFixed(1)} / ${gpu.vram_total_gb.toFixed(0)} GiB` : '—'}
            />
          </div>

          <div className="t3-card">
            <RadialGauge
              pct={ramPct}
              color="#a855f7"
              label="Host RAM"
              value={hardware ? `${hardware.ram_used_gb.toFixed(1)} / ${hardware.ram_total_gb.toFixed(0)} GiB` : '—'}
            />
          </div>

          <div className="t3-card" style={{ display: 'flex', flexDirection: 'column', justifyContent: 'center', gap: 4 }}>
            <div style={{ fontSize: 11, textTransform: 'uppercase', letterSpacing: '0.06em', color: 'var(--fg-muted)' }}>
              Active Silicon
            </div>
            <div style={{ fontSize: 14.5, fontWeight: 600, color: 'var(--fg)' }}>
              {gpu ? gpu.name.replace('NVIDIA GeForce ', '') : 'CPU Mode'}
            </div>
            <div style={{ fontSize: 11.5, fontFamily: 'var(--font-mono)', color: 'var(--fg-muted)' }}>
              {gpu ? `${gpu.sm_arch} · ${gpu.est_bandwidth_gbs} GB/s · ${gpu.l2_cache_mb}MB L2` : 'No CUDA GPU'}
            </div>
          </div>

          <div className="t3-card" style={{ display: 'flex', flexDirection: 'column', justifyContent: 'center', gap: 6 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ fontSize: 11, textTransform: 'uppercase', letterSpacing: '0.06em', color: 'var(--fg-muted)' }}>
                vLLM Runtime
              </span>
              <span className={`t3-pill ${vllmStatus?.healthy ? 'green' : ''}`}>
                {vllmStatus?.healthy ? 'Ready' : vllmStatus?.running ? 'Starting' : 'Idle'}
              </span>
            </div>
            <div style={{ fontSize: 14, fontWeight: 600, fontFamily: 'var(--font-mono)' }}>
              {vllmStatus?.platform_mode === 'windows_wsl2'
                ? `WSL2 · ${vllmStatus.wsl_distro || 'Ubuntu'}`
                : vllmStatus?.platform_mode === 'linux_native'
                  ? 'Linux Native'
                  : vllmStatus?.platform_mode === 'external_endpoint'
                    ? 'External URL'
                    : 'WSL2 Needed'}
            </div>
          </div>
        </div>

        {/* Model Studio Bento Grid */}
        <section className="t3-card" style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12 }}>
            <div>
              <div style={{ fontWeight: 600, fontSize: 15, display: 'flex', alignItems: 'center', gap: 8 }}>
                <HardDrive size={15} style={{ color: '#60a5fa' }} />
                <span>Local Models</span>
              </div>
              <p style={{ margin: '2px 0 0', fontSize: 12.5, color: 'var(--fg-muted)' }}>
                Select quantization &amp; context window, then load into memory. Only loaded models appear in chat.
              </p>
            </div>
            <button type="button" className="t3-btn" onClick={() => setShowCustomForm((v) => !v)}>
              <Plus size={13} />
              <span>Add Model</span>
            </button>
          </div>

          {showCustomForm && (
            <form onSubmit={handleAddCustom} className="t3-card" style={{ background: 'rgba(4, 8, 20, 0.7)', display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 10 }}>
                <div className="t3-field">
                  <label>Display Name</label>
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
                <button type="submit" className="t3-btn t3-btn-primary">Register Model</button>
              </div>
            </form>
          )}

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(320px, 1fr))', gap: 14 }}>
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
              const memShare = gpu && gpu.vram_total_gb > 0 ? Math.min(100, ((qObj?.vram_gb || 0) / gpu.vram_total_gb) * 100) : 25;

              const reasoningLabel =
                item.reasoning.mode === 'toggle'
                  ? 'Off / Thinking'
                  : item.reasoning.mode === 'effort'
                    ? item.reasoning.levels.join(' / ')
                    : item.reasoning.mode === 'always'
                      ? 'Always Thinking'
                      : 'Standard';

              return (
                <div
                  key={item.id}
                  className="t3-card"
                  style={{
                    background: 'rgba(6, 10, 24, 0.72)',
                    padding: 16,
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 12,
                    borderColor: isLoaded ? 'rgba(52, 211, 153, 0.45)' : undefined,
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 8 }}>
                    <div>
                      <div style={{ fontWeight: 600, fontSize: 14.5 }}>{item.name}</div>
                      <div style={{ fontSize: 11, fontFamily: 'var(--font-mono)', color: 'var(--fg-subtle)', marginTop: 2 }}>
                        {item.hf_id}
                      </div>
                    </div>
                    <span className={`t3-pill ${isLoaded ? 'green' : ''}`}>
                      {isLoaded ? <><CheckCircle2 size={10} /><span>Loaded</span></> : item.local_exists ? 'On Disk' : 'Remote'}
                    </span>
                  </div>

                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                    <span className="t3-pill">{item.params_label}</span>
                    <span className={`t3-pill ${item.reasoning.supported ? 'blue' : ''}`}>
                      Reasoning: {reasoningLabel}
                    </span>
                  </div>

                  {/* Quantization + Backend */}
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 112px', gap: 8 }}>
                    <div className="t3-field">
                      <label>Quantization</label>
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
                      <label>Engine</label>
                      <select
                        className="t3-select"
                        value={backend}
                        disabled={isLoaded}
                        onChange={(e) =>
                          setSelectedBackends((p) => ({ ...p, [item.id]: e.target.value as 'ult_native' | 'vllm' }))
                        }
                      >
                        <option value="ult_native">Native</option>
                        <option value="vllm">vLLM</option>
                      </select>
                    </div>
                  </div>

                  {/* Interactive Context Window Pill Bar */}
                  <div className="t3-field">
                    <label>Context Window</label>
                    <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap' }}>
                      {CONTEXT_PRESETS.filter((c) => c <= item.max_context).map((c) => {
                        const active = ctx === c;
                        return (
                          <button
                            key={c}
                            type="button"
                            disabled={isLoaded}
                            className={`t3-seg-btn ${active ? 'active' : ''}`}
                            style={{
                              border: `1px solid ${active ? 'rgba(96, 165, 250, 0.5)' : 'var(--border)'}`,
                              fontFamily: 'var(--font-mono)',
                              fontSize: 11,
                              padding: '3px 8px',
                            }}
                            onClick={() => setSelectedContexts((p) => ({ ...p, [item.id]: c }))}
                          >
                            {c / 1024}K
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  {/* Visual VRAM Footprint Bar + Load CTA */}
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 8, paddingTop: 6, borderTop: '1px solid var(--border)' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, fontFamily: 'var(--font-mono)', color: 'var(--fg-muted)' }}>
                      <span>VRAM {qObj?.vram_gb.toFixed(1)}G · RAM {qObj?.ram_gb.toFixed(1)}G</span>
                      <span>~{qObj?.base_b1_tps_3060} tok/s</span>
                    </div>
                    <div style={{ height: 4, borderRadius: 999, background: 'rgba(148,180,255,0.12)', overflow: 'hidden' }}>
                      <div style={{ width: `${memShare}%`, height: '100%', background: 'linear-gradient(90deg, #3b82f6, #8b5cf6)' }} />
                    </div>

                    <div style={{ display: 'flex', justifyContent: 'flex-end', marginTop: 2 }}>
                      {isLoaded ? (
                        <button type="button" className="t3-btn t3-btn-danger" style={{ width: '100%' }} disabled={isBusy} onClick={() => void handleUnloadModel(item)}>
                          {isBusy ? <Loader2 size={12} className="spin" /> : <Trash2 size={12} />}
                          <span>Unload from Memory</span>
                        </button>
                      ) : (
                        <button type="button" className="t3-btn t3-btn-primary" style={{ width: '100%' }} disabled={isBusy} onClick={() => void handleLoadModel(item)}>
                          {isBusy ? <Loader2 size={12} className="spin" /> : <Play size={12} />}
                          <span>{isBusy ? 'Loading Weights...' : 'Load into Memory'}</span>
                        </button>
                      )}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </section>

        {/* Auto-vLLM Control Studio (2-Column Dribbble Split) */}
        <section className="t3-card" style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
            <div>
              <div style={{ fontWeight: 600, fontSize: 15, display: 'flex', alignItems: 'center', gap: 8 }}>
                <Server size={15} style={{ color: '#a855f7' }} />
                <span>Automatic vLLM Engine</span>
                <span className={`t3-pill ${vllmStatus?.healthy ? 'green' : ''}`}>
                  {vllmStatus?.healthy ? 'Healthy & Serving' : vllmStatus?.running ? 'Starting...' : 'Stopped'}
                </span>
              </div>
              <p style={{ margin: '2px 0 0', fontSize: 12.5, color: 'var(--fg-muted)' }}>
                Powers parallel continuous-batching subagents for <code>/orchestrator</code>. One-click auto-install on Linux or Windows WSL2.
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
                  <span>Launch vLLM</span>
                </button>
              )}
            </div>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(340px, 1fr))', gap: 16 }}>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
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
                <div className="t3-field">
                  <label>External Endpoint URL</label>
                  <input
                    className="t3-input"
                    value={vllmDraft.endpoint ?? 'http://127.0.0.1:8000'}
                    onChange={(e) => setVllmDraft((p) => ({ ...p, endpoint: e.target.value }))}
                  />
                </div>
              ) : (
                <div className="t3-field">
                  <label>Served Model</label>
                  <input
                    className="t3-input"
                    value={vllmDraft.model ?? 'LiquidAI/LFM3-1.7B'}
                    onChange={(e) => setVllmDraft((p) => ({ ...p, model: e.target.value }))}
                  />
                </div>
              )}

              <div className="t3-field">
                <label>Max Context</label>
                <select
                  className="t3-select"
                  value={vllmDraft.max_model_len ?? 32768}
                  onChange={(e) => setVllmDraft((p) => ({ ...p, max_model_len: Number(e.target.value) }))}
                >
                  {CONTEXT_PRESETS.map((c) => (
                    <option key={c} value={c}>{c / 1024}K tokens</option>
                  ))}
                </select>
              </div>

              <div className="t3-field">
                <label>KV Cache Dtype</label>
                <select
                  className="t3-select"
                  value={vllmDraft.kv_cache_dtype ?? 'fp8'}
                  onChange={(e) => setVllmDraft((p) => ({ ...p, kv_cache_dtype: e.target.value }))}
                >
                  <option value="fp8">FP8 (2× concurrency)</option>
                  <option value="auto">Auto (FP16)</option>
                </select>
              </div>

              <div className="t3-field">
                <label>GPU Utilization ({Math.round((vllmDraft.gpu_memory_utilization ?? 0.88) * 100)}%)</label>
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
                <label>Max Seqs &amp; Port</label>
                <div style={{ display: 'flex', gap: 6 }}>
                  <input
                    className="t3-input"
                    type="number"
                    value={vllmDraft.max_num_seqs ?? 32}
                    onChange={(e) => setVllmDraft((p) => ({ ...p, max_num_seqs: Number(e.target.value) }))}
                  />
                  <input
                    className="t3-input"
                    type="number"
                    value={vllmDraft.port ?? 8000}
                    onChange={(e) => setVllmDraft((p) => ({ ...p, port: Number(e.target.value) }))}
                  />
                </div>
              </div>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              <div style={{ fontSize: 11.5, color: 'var(--fg-muted)', display: 'flex', alignItems: 'center', gap: 6 }}>
                <Terminal size={12} />
                <span>Live vLLM Setup &amp; Server Console</span>
              </div>
              <pre className="t3-log" style={{ flex: 1, minHeight: 170, margin: 0 }}>
                {activeLogs.length > 0 ? activeLogs.join('\n') : 'Ready — click Auto-Install vLLM or Launch vLLM to stream live output.'}
              </pre>
            </div>
          </div>
        </section>

        {/* Orchestrator Capacity Visual Forecast */}
        {capacity && (
          <section className="t3-card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
              <div style={{ fontWeight: 600, fontSize: 14.5, display: 'flex', alignItems: 'center', gap: 8 }}>
                <Network size={15} style={{ color: '#60a5fa' }} />
                <span>Orchestrator Subagent Capacity</span>
              </div>
              <span className="t3-pill blue">
                <Zap size={11} />
                <span>Up to {capacity.max_total_concurrent_subagents} concurrent subagents</span>
              </span>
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
                    <td style={{ fontWeight: 550, color: 'var(--fg)' }}>{m.display_name}</td>
                    <td style={{ fontFamily: 'var(--font-mono)', fontSize: 11.5 }}>{m.quant}</td>
                    <td style={{ fontFamily: 'var(--font-mono)' }}>{m.context_window / 1024}K</td>
                    <td style={{ fontWeight: 650, color: '#60a5fa' }}>{m.max_concurrent_subagents}</td>
                    <td style={{ fontFamily: 'var(--font-mono)' }}>{m.est_tps_per_agent_rec} → {m.est_tps_per_agent_max} tok/s</td>
                    <td style={{ fontFamily: 'var(--font-mono)', color: 'var(--green)', fontWeight: 600 }}>{m.est_aggregate_tps_max} tok/s</td>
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
