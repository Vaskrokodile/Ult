import { useEffect, useState } from 'react';
import {
  CheckCircle2,
  Cpu,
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
  const vramPct = gpu && gpu.vram_total_gb > 0 ? Math.min(100, (gpu.vram_used_gb / gpu.vram_total_gb) * 100) : 0;
  const ramPct =
    hardware && hardware.ram_total_gb > 0 ? Math.min(100, (hardware.ram_used_gb / hardware.ram_total_gb) * 100) : 0;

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
      onToast(`Loaded ${item.name} into memory (${ctx / 1024}K ctx)`);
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
    } catch (e) {
      onToast(`Unload failed: ${e instanceof Error ? e.message : String(e)}`);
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

  const handleAutoInstallVllm = async () => {
    setVllmBusy(true);
    try {
      const res = await ultApi.setupVllm();
      if (!res.ok) {
        onToast(res.error || 'vLLM setup could not start');
      } else {
        onToast('Automated vLLM installation started — streaming logs below');
      }
      await onRefreshAll();
    } catch (err) {
      onToast(`vLLM setup error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setVllmBusy(false);
    }
  };

  const handleStartVllm = async () => {
    setVllmBusy(true);
    try {
      const res = await ultApi.startVllm(vllmDraft);
      if (!res.ok) {
        onToast(res.error || 'Failed to start vLLM');
      } else {
        onToast(`vLLM starting on ${res.endpoint}`);
      }
      await onRefreshAll();
    } catch (err) {
      onToast(`vLLM start error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setVllmBusy(false);
    }
  };

  const handleStopVllm = async () => {
    setVllmBusy(true);
    try {
      await ultApi.stopVllm();
      await onRefreshAll();
      onToast('Stopped vLLM server');
    } finally {
      setVllmBusy(false);
    }
  };

  const activeLogs = vllmLogs.length > 0 ? vllmLogs : vllmStatus?.recent_logs ?? [];

  return (
    <div className="ult-page-scroll">
      <div className="ult-container">
        {/* Section A: Live Hardware Telemetry */}
        <section className="ult-card">
          <div className="ult-section-header">
            <div className="ult-section-title">
              <Cpu size={15} style={{ color: 'var(--indigo-400)' }} />
              <span>Detected Hardware &amp; Memory Budget</span>
            </div>
            <button type="button" className="ult-btn" onClick={() => onRefreshAll()}>
              <RefreshCw size={12} />
              <span>Refresh</span>
            </button>
          </div>

          <div className="ult-hw-grid">
            <div className="ult-stat-box">
              <span className="ult-stat-label">Primary GPU</span>
              <span className="ult-stat-value">{gpu ? gpu.name : 'No CUDA GPU Detected'}</span>
              <span className="ult-muted">
                {gpu ? `${gpu.sm_arch} · ${gpu.est_bandwidth_gbs} GB/s · ${gpu.l2_cache_mb} MB L2` : 'CPU fallback'}
              </span>
            </div>

            <div className="ult-stat-box">
              <span className="ult-stat-label">GPU VRAM</span>
              <span className="ult-stat-value">
                {gpu ? `${gpu.vram_used_gb.toFixed(1)} / ${gpu.vram_total_gb.toFixed(1)} GiB` : '—'}
              </span>
              <div className="ult-bar-track">
                <div className="ult-bar-fill" style={{ width: `${vramPct}%` }} />
              </div>
            </div>

            <div className="ult-stat-box">
              <span className="ult-stat-label">System RAM (Expert Offload)</span>
              <span className="ult-stat-value">
                {hardware ? `${hardware.ram_used_gb.toFixed(1)} / ${hardware.ram_total_gb.toFixed(1)} GiB` : '—'}
              </span>
              <div className="ult-bar-track">
                <div className="ult-bar-fill" style={{ width: `${ramPct}%`, background: '#2CC873' }} />
              </div>
            </div>

            <div className="ult-stat-box">
              <span className="ult-stat-label">vLLM Runtime Environment</span>
              <span className="ult-stat-value">
                {vllmStatus?.platform_mode === 'windows_wsl2'
                  ? `WSL2 (${vllmStatus.wsl_distro || 'Ubuntu'})`
                  : vllmStatus?.platform_mode === 'linux_native'
                    ? 'Linux Native'
                    : vllmStatus?.platform_mode === 'external_endpoint'
                      ? 'External Endpoint'
                      : 'WSL2 Required'}
              </span>
              <span className="ult-muted">
                {vllmStatus?.installed
                  ? `vLLM ${vllmStatus.vllm_version || 'installed'}`
                  : 'Click Auto-Install vLLM below'}
              </span>
            </div>
          </div>
        </section>

        {/* Section B: Explicit Model Loader (Loaded Models Only Appear in Chat Selector) */}
        <section className="ult-card">
          <div className="ult-section-header">
            <div>
              <div className="ult-section-title">
                <HardDrive size={15} style={{ color: 'var(--indigo-400)' }} />
                <span>Local Models — Load into VRAM / RAM</span>
              </div>
              <p className="ult-muted" style={{ marginTop: 3 }}>
                Only models explicitly loaded here appear in the Workspace model selector, paired with their real detected reasoning levels.
              </p>
            </div>
            <button type="button" className="ult-btn" onClick={() => setShowCustomForm((v) => !v)}>
              <Plus size={13} />
              <span>Add Custom Model</span>
            </button>
          </div>

          {showCustomForm && (
            <form
              onSubmit={handleAddCustom}
              className="ult-card"
              style={{ marginBottom: 14, background: '#0B0B0F' }}
            >
              <div className="ult-field-grid" style={{ gridTemplateColumns: 'repeat(4, 1fr)' }}>
                <div className="ult-field">
                  <label>Display Name</label>
                  <input
                    className="ult-input"
                    value={customName}
                    onChange={(e) => setCustomName(e.target.value)}
                    placeholder="Qwen3.8-Flash-Next"
                    required
                  />
                </div>
                <div className="ult-field">
                  <label>HuggingFace Repo ID</label>
                  <input
                    className="ult-input"
                    value={customHfId}
                    onChange={(e) => setCustomHfId(e.target.value)}
                    placeholder="org/model-name"
                    required
                  />
                </div>
                <div className="ult-field">
                  <label>Local Path (Optional)</label>
                  <input
                    className="ult-input"
                    value={customPath}
                    onChange={(e) => setCustomPath(e.target.value)}
                    placeholder="E:\models\..."
                  />
                </div>
                <div className="ult-field">
                  <label>Est. VRAM (GiB)</label>
                  <input
                    className="ult-input"
                    type="number"
                    step="0.5"
                    value={customVram}
                    onChange={(e) => setCustomVram(e.target.value)}
                  />
                </div>
              </div>
              <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8, marginTop: 10 }}>
                <button type="button" className="ult-btn" onClick={() => setShowCustomForm(false)}>
                  Cancel
                </button>
                <button type="submit" className="ult-btn ult-btn-primary">
                  Register Model
                </button>
              </div>
            </form>
          )}

          <div className="ult-models-grid">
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
                  ? 'Real Reasoning: Off / Thinking'
                  : item.reasoning.mode === 'effort'
                    ? `Real Reasoning: ${item.reasoning.levels.join(' / ')}`
                    : item.reasoning.mode === 'always'
                      ? 'Real Reasoning: Always Thinking'
                      : 'Standard (No Native Thinking)';

              return (
                <div key={item.id} className={`ult-model-card ${isLoaded ? 'is-loaded' : ''}`}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 8 }}>
                    <div>
                      <div style={{ fontWeight: 600, fontSize: 14 }}>{item.name}</div>
                      <div className="ult-muted" style={{ fontSize: 11.5, fontFamily: 'var(--font-mono)' }}>
                        {item.hf_id}
                      </div>
                    </div>
                    <span className={`ult-pill ${isLoaded ? 'green' : ''}`}>
                      {isLoaded ? (
                        <>
                          <CheckCircle2 size={11} />
                          <span>Loaded</span>
                        </>
                      ) : item.local_exists ? (
                        <span>On Disk</span>
                      ) : (
                        <span>Remote / HF</span>
                      )}
                    </span>
                  </div>

                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                    <span className="ult-pill">{item.architecture}</span>
                    <span className={`ult-pill ${item.reasoning.supported ? 'indigo' : ''}`}>{reasoningLabel}</span>
                  </div>

                  <div className="ult-field-grid">
                    <div className="ult-field">
                      <label>Quantization</label>
                      <select
                        className="ult-select"
                        value={qId}
                        disabled={isLoaded}
                        onChange={(e) => setSelectedQuants((p) => ({ ...p, [item.id]: e.target.value }))}
                      >
                        {item.quants.map((q) => (
                          <option key={q.id} value={q.id}>
                            {q.label}
                          </option>
                        ))}
                      </select>
                    </div>

                    <div className="ult-field">
                      <label>Context Window</label>
                      <select
                        className="ult-select"
                        value={ctx}
                        disabled={isLoaded}
                        onChange={(e) => setSelectedContexts((p) => ({ ...p, [item.id]: Number(e.target.value) }))}
                      >
                        {CONTEXT_PRESETS.filter((c) => c <= item.max_context).map((c) => (
                          <option key={c} value={c}>
                            {c / 1024}K ({c.toLocaleString()} tokens)
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>

                  <div
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      gap: 10,
                      paddingTop: 4,
                      borderTop: '1px solid var(--b-border)',
                    }}
                  >
                    <div className="ult-muted" style={{ fontFamily: 'var(--font-mono)', fontSize: 11.5 }}>
                      VRAM: <strong>{qObj?.vram_gb.toFixed(1)}G</strong> · RAM: <strong>{qObj?.ram_gb.toFixed(1)}G</strong>
                      {' · '}
                      <select
                        className="ult-select"
                        style={{ padding: '2px 5px', fontSize: 11 }}
                        value={backend}
                        disabled={isLoaded}
                        onChange={(e) =>
                          setSelectedBackends((p) => ({
                            ...p,
                            [item.id]: e.target.value as 'ult_native' | 'vllm',
                          }))
                        }
                      >
                        <option value="ult_native">ult Native</option>
                        <option value="vllm">vLLM</option>
                      </select>
                    </div>

                    {isLoaded ? (
                      <button
                        type="button"
                        className="ult-btn ult-btn-danger"
                        disabled={isBusy}
                        onClick={() => handleUnloadModel(item)}
                      >
                        {isBusy ? <Loader2 size={12} className="spin" /> : <Trash2 size={12} />}
                        <span>Unload</span>
                      </button>
                    ) : (
                      <button
                        type="button"
                        className="ult-btn ult-btn-primary"
                        disabled={isBusy}
                        onClick={() => handleLoadModel(item)}
                      >
                        {isBusy ? <Loader2 size={12} className="spin" /> : <Play size={12} />}
                        <span>Load into Memory</span>
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </section>

        {/* Section C: Automatic vLLM Setup & Lifecycle */}
        <section className="ult-card">
          <div className="ult-section-header">
            <div>
              <div className="ult-section-title">
                <Server size={15} style={{ color: 'var(--indigo-400)' }} />
                <span>Automatic vLLM Setup &amp; Continuous Batching Server</span>
                <span className={`ult-pill ${vllmStatus?.healthy ? 'green' : 'amber'}`}>
                  {vllmStatus?.healthy ? 'Healthy & Serving' : vllmStatus?.running ? 'Starting...' : 'Stopped'}
                </span>
              </div>
              <p className="ult-muted" style={{ marginTop: 3 }}>
                Required for <code>/orchestrator</code> parallel multi-agent swarms. Automatically provisions vLLM on Linux or via Windows WSL2 CUDA passthrough, or connects to an external vLLM server.
              </p>
            </div>

            <div style={{ display: 'flex', gap: 8 }}>
              <button
                type="button"
                className="ult-btn"
                disabled={vllmBusy || Boolean(vllmStatus?.installing)}
                onClick={handleAutoInstallVllm}
              >
                {vllmStatus?.installing ? <Loader2 size={12} className="spin" /> : <Download size={12} />}
                <span>{vllmStatus?.installed ? 'Reinstall / Update vLLM' : 'Auto-Install vLLM'}</span>
              </button>

              {vllmStatus?.running ? (
                <button type="button" className="ult-btn ult-btn-danger" disabled={vllmBusy} onClick={handleStopVllm}>
                  <Square size={12} />
                  <span>Stop vLLM</span>
                </button>
              ) : (
                <button type="button" className="ult-btn ult-btn-primary" disabled={vllmBusy} onClick={handleStartVllm}>
                  <Play size={12} />
                  <span>Start vLLM</span>
                </button>
              )}
            </div>
          </div>

          <div className="ult-field-grid" style={{ gridTemplateColumns: 'repeat(4, minmax(0, 1fr))' }}>
            <div className="ult-field">
              <label>Mode</label>
              <select
                className="ult-select"
                value={vllmDraft.mode ?? 'auto'}
                onChange={(e) => setVllmDraft((p) => ({ ...p, mode: e.target.value as 'auto' | 'external' }))}
              >
                <option value="auto">Managed Local (Linux / WSL2)</option>
                <option value="external">External vLLM Endpoint URL</option>
              </select>
            </div>

            {vllmDraft.mode === 'external' ? (
              <div className="ult-field" style={{ gridColumn: 'span 3' }}>
                <label>External vLLM Endpoint URL</label>
                <input
                  className="ult-input"
                  value={vllmDraft.endpoint ?? 'http://127.0.0.1:8000'}
                  onChange={(e) => setVllmDraft((p) => ({ ...p, endpoint: e.target.value }))}
                  placeholder="http://127.0.0.1:8000"
                />
              </div>
            ) : (
              <>
                <div className="ult-field">
                  <label>Served Model (HF ID or Local Path)</label>
                  <input
                    className="ult-input"
                    value={vllmDraft.model ?? 'LiquidAI/LFM3-1.7B'}
                    onChange={(e) => setVllmDraft((p) => ({ ...p, model: e.target.value }))}
                  />
                </div>
                <div className="ult-field">
                  <label>Max Context (`--max-model-len`)</label>
                  <select
                    className="ult-select"
                    value={vllmDraft.max_model_len ?? 32768}
                    onChange={(e) => setVllmDraft((p) => ({ ...p, max_model_len: Number(e.target.value) }))}
                  >
                    {CONTEXT_PRESETS.map((c) => (
                      <option key={c} value={c}>
                        {c / 1024}K ({c})
                      </option>
                    ))}
                  </select>
                </div>
                <div className="ult-field">
                  <label>KV Cache Dtype</label>
                  <select
                    className="ult-select"
                    value={vllmDraft.kv_cache_dtype ?? 'fp8'}
                    onChange={(e) => setVllmDraft((p) => ({ ...p, kv_cache_dtype: e.target.value }))}
                  >
                    <option value="fp8">FP8 (2× concurrency)</option>
                    <option value="auto">Auto (FP16/BF16)</option>
                  </select>
                </div>
              </>
            )}

            <div className="ult-field">
              <label>Quantization Flag</label>
              <select
                className="ult-select"
                value={vllmDraft.quantization ?? ''}
                onChange={(e) => setVllmDraft((p) => ({ ...p, quantization: e.target.value }))}
              >
                <option value="">Auto / Native</option>
                <option value="fp8">fp8</option>
                <option value="awq">awq</option>
                <option value="gptq">gptq</option>
                <option value="bitsandbytes">bitsandbytes</option>
              </select>
            </div>

            <div className="ult-field">
              <label>GPU Memory Utilization ({Math.round((vllmDraft.gpu_memory_utilization ?? 0.88) * 100)}%)</label>
              <input
                type="range"
                min="0.50"
                max="0.95"
                step="0.01"
                value={vllmDraft.gpu_memory_utilization ?? 0.88}
                onChange={(e) => setVllmDraft((p) => ({ ...p, gpu_memory_utilization: parseFloat(e.target.value) }))}
              />
            </div>

            <div className="ult-field">
              <label>Max Concurrent Seqs (`--max-num-seqs`)</label>
              <input
                className="ult-input"
                type="number"
                min={1}
                max={256}
                value={vllmDraft.max_num_seqs ?? 32}
                onChange={(e) => setVllmDraft((p) => ({ ...p, max_num_seqs: Number(e.target.value) }))}
              />
            </div>

            <div className="ult-field">
              <label>Port &amp; Prefix Caching</label>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <input
                  className="ult-input"
                  style={{ width: 82 }}
                  type="number"
                  value={vllmDraft.port ?? 8000}
                  onChange={(e) => setVllmDraft((p) => ({ ...p, port: Number(e.target.value) }))}
                />
                <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
                  <input
                    type="checkbox"
                    checked={Boolean(vllmDraft.enable_prefix_caching ?? true)}
                    onChange={(e) => setVllmDraft((p) => ({ ...p, enable_prefix_caching: e.target.checked }))}
                  />
                  <span>Prefix Cache</span>
                </label>
              </div>
            </div>
          </div>

          {activeLogs.length > 0 && (
            <div style={{ marginTop: 14 }}>
              <div className="ult-muted" style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 6 }}>
                <Terminal size={12} />
                <span>Live vLLM Setup &amp; Server Output</span>
              </div>
              <div className="ult-log-box">{activeLogs.join('\n')}</div>
            </div>
          )}
        </section>

        {/* Section D: Live Orchestrator Capacity Forecast */}
        {capacity && (
          <section className="ult-card">
            <div className="ult-section-header">
              <div className="ult-section-title">
                <Network size={15} style={{ color: 'var(--indigo-400)' }} />
                <span>
                  Calculated `/orchestrator` Subagent Capacity{' '}
                  {capacity.is_preview ? '(Preview — Load Models to Lock In)' : '(Active Loaded Models)'}
                </span>
              </div>
              <span className="ult-pill indigo">
                Up to {capacity.max_total_concurrent_subagents} concurrent subagents
              </span>
            </div>

            <table className="ult-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Quant</th>
                  <th>Context</th>
                  <th>Max Subagents</th>
                  <th>Recommended</th>
                  <th>Speed / Subagent</th>
                  <th>Aggregate Speed</th>
                </tr>
              </thead>
              <tbody>
                {capacity.models.map((m) => (
                  <tr key={m.model_id}>
                    <td style={{ fontWeight: 500 }}>{m.display_name}</td>
                    <td style={{ fontFamily: 'var(--font-mono)', fontSize: 12 }}>{m.quant}</td>
                    <td style={{ fontFamily: 'var(--font-mono)' }}>{m.context_window / 1024}K</td>
                    <td style={{ fontWeight: 700, color: 'var(--indigo-300)' }}>{m.max_concurrent_subagents}</td>
                    <td>{m.recommended_subagents}</td>
                    <td style={{ fontFamily: 'var(--font-mono)' }}>
                      {m.est_tps_per_agent_rec} → {m.est_tps_per_agent_max} tok/s
                    </td>
                    <td style={{ fontFamily: 'var(--font-mono)', color: '#79E6A9', fontWeight: 600 }}>
                      {m.est_aggregate_tps_max} tok/s
                    </td>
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
