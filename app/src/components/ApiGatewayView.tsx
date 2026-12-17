import { useEffect, useState } from 'react';
import {
  Ban,
  Check,
  Copy,
  KeyRound,
  Play,
  Plus,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Terminal,
  Trash2,
} from 'lucide-react';
import { API_BASE, ultApi } from '../lib/api';
import type { ApiKeysStateDTO, LoadedModelDTO } from '../types';

interface ApiGatewayViewProps {
  loadedModels: LoadedModelDTO[];
  onToast: (msg: string) => void;
}

export function ApiGatewayView({ loadedModels, onToast }: ApiGatewayViewProps) {
  const [state, setState] = useState<ApiKeysStateDTO | null>(null);
  const [loading, setLoading] = useState(true);

  const [keyName, setKeyName] = useState('Cursor / Cline / OpenCode');
  const [rateLimit, setRateLimit] = useState(60);
  const [selectedModels, setSelectedModels] = useState<string[]>([]);
  const [creating, setCreating] = useState(false);
  const [newlyCreatedKey, setNewlyCreatedKey] = useState<string | null>(null);

  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [snippetTab, setSnippetTab] = useState<'curl' | 'python' | 'ide'>('curl');

  const [testKey, setTestKey] = useState('');
  const [testPrompt, setTestPrompt] = useState('Reply with: ult OpenAI gateway online');
  const [testRunning, setTestRunning] = useState(false);
  const [testOutput, setTestOutput] = useState<string | null>(null);

  const refresh = async () => {
    setLoading(true);
    try {
      const data = await ultApi.getApiKeys();
      setState(data);
    } catch (e) {
      onToast(`Failed to load API keys: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void refresh();
  }, [loadedModels.length]);

  const copyText = (id: string, text: string) => {
    navigator.clipboard.writeText(text);
    setCopiedId(id);
    window.setTimeout(() => setCopiedId((cur) => (cur === id ? null : cur)), 1800);
  };

  const handleCreateKey = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!keyName.trim()) return;
    setCreating(true);
    try {
      const res = await ultApi.createApiKey({
        name: keyName.trim(),
        allowed_models: selectedModels,
        rate_limit_rpm: rateLimit,
      });
      setNewlyCreatedKey(res.api_key);
      setTestKey(res.api_key);
      setKeyName('');
      setSelectedModels([]);
      await refresh();
      onToast('Generated new OpenAI-compatible API key');
    } catch (err) {
      onToast(`Create failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setCreating(false);
    }
  };

  const handleToggleAuth = async () => {
    if (!state) return;
    try {
      await ultApi.updateApiKeySettings(!state.require_auth);
      await refresh();
      onToast(!state.require_auth ? 'Bearer API key required on /v1/*' : 'Open loopback mode enabled on /v1/*');
    } catch (err) {
      onToast(`Error: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const runLiveTest = async (mode: 'models' | 'chat') => {
    setTestRunning(true);
    setTestOutput(null);
    const t0 = performance.now();
    try {
      const headers: Record<string, string> = { 'Content-Type': 'application/json' };
      if (testKey.trim()) headers.Authorization = `Bearer ${testKey.trim()}`;

      if (mode === 'models') {
        const res = await fetch(`${API_BASE}/v1/models`, { headers });
        const txt = await res.text();
        setTestOutput(`HTTP ${res.status} (${Math.round(performance.now() - t0)} ms)\n${txt}`);
      } else {
        const targetModel = loadedModels[0]?.id || 'lfm3-1.7b';
        const res = await fetch(`${API_BASE}/v1/chat/completions`, {
          method: 'POST',
          headers,
          body: JSON.stringify({
            model: targetModel,
            messages: [{ role: 'user', content: testPrompt }],
            max_tokens: 64,
            temperature: 0.2,
            stream: false,
          }),
        });
        const txt = await res.text();
        setTestOutput(`HTTP ${res.status} (${Math.round(performance.now() - t0)} ms)\n${txt}`);
      }
      await refresh();
    } catch (err) {
      setTestOutput(`Error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setTestRunning(false);
    }
  };

  const baseUrl = state?.base_url || 'http://127.0.0.1:8765/v1';
  const activeKeyPlaceholder = newlyCreatedKey || testKey || 'sk-ult-YOUR_API_KEY';
  const sampleModel = loadedModels[0]?.id || 'lfm3-1.7b';

  const snippets: Record<'curl' | 'python' | 'ide', string> = {
    curl: `curl ${baseUrl}/chat/completions \\
  -H "Content-Type: application/json" \\
  -H "Authorization: Bearer ${activeKeyPlaceholder}" \\
  -d '{
    "model": "${sampleModel}",
    "messages": [{"role": "user", "content": "Hello from local ult!"}],
    "stream": true
  }'`,
    python: `from openai import OpenAI

client = OpenAI(
    base_url="${baseUrl}",
    api_key="${activeKeyPlaceholder}",
)

resp = client.chat.completions.create(
    model="${sampleModel}",
    messages=[{"role": "user", "content": "Write a concise Python helper."}],
    stream=True,
)
for chunk in resp:
    print(chunk.choices[0].delta.content or "", end="", flush=True)`,
    ide: `{
  "provider": "openai-compatible",
  "baseURL": "${baseUrl}",
  "apiKey": "${activeKeyPlaceholder}",
  "model": "${sampleModel}"
}`,
  };

  return (
    <div className="ult-page-scroll">
      <div className="ult-container">
        {/* Header & Base URL */}
        <section className="ult-card">
          <div className="ult-section-header" style={{ marginBottom: 0 }}>
            <div>
              <div className="ult-section-title">
                <KeyRound size={15} style={{ color: 'var(--indigo-400)' }} />
                <span>OpenAI-Compatible API Endpoint &amp; Keys</span>
                <span className="ult-pill green">
                  {loadedModels.length} loaded model{loadedModels.length === 1 ? '' : 's'} exposed
                </span>
              </div>
              <p className="ult-muted" style={{ marginTop: 4 }}>
                Connect Cursor, Cline, OpenCode, Continue, or any OpenAI SDK client directly to your local{' '}
                <code>ult</code> models.
              </p>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
              <div
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 8,
                  padding: '6px 10px',
                  borderRadius: 8,
                  background: '#0B0B0F',
                  border: '1px solid var(--b-border-card)',
                  fontFamily: 'var(--font-mono)',
                  fontSize: 12,
                  color: 'var(--indigo-300)',
                }}
              >
                <span>{baseUrl}</span>
                <button
                  type="button"
                  className="ult-btn"
                  style={{ height: 22, padding: '0 6px' }}
                  onClick={() => copyText('baseUrl', baseUrl)}
                >
                  {copiedId === 'baseUrl' ? <Check size={11} /> : <Copy size={11} />}
                </button>
              </div>

              <button
                type="button"
                className={`ult-btn ${state?.require_auth ? '' : 'ult-btn-danger'}`}
                onClick={() => void handleToggleAuth()}
              >
                {state?.require_auth ? <ShieldCheck size={12} /> : <ShieldAlert size={12} />}
                <span>{state?.require_auth ? 'Bearer Auth Required' : 'Auth Disabled (Open)'}</span>
              </button>

              <button type="button" className="ult-btn" onClick={() => void refresh()}>
                <RefreshCw size={12} className={loading ? 'spin' : ''} />
              </button>
            </div>
          </div>
        </section>

        {/* Copy-once key reveal */}
        {newlyCreatedKey && (
          <section
            className="ult-card"
            style={{ borderColor: 'rgba(44, 200, 115, 0.5)', background: 'rgba(44, 200, 115, 0.08)' }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
              <span style={{ fontWeight: 600, fontSize: 13, color: '#79E6A9' }}>
                API Key Generated — Copy it now (stored as SHA-256 hash only; won&apos;t be shown again)
              </span>
              <button type="button" className="ult-btn" style={{ height: 24 }} onClick={() => setNewlyCreatedKey(null)}>
                Dismiss
              </button>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <code
                style={{
                  flex: 1,
                  padding: '8px 10px',
                  borderRadius: 6,
                  background: '#0A0A0E',
                  border: '1px solid var(--b-border)',
                  fontFamily: 'var(--font-mono)',
                  fontSize: 12.5,
                  wordBreak: 'break-all',
                }}
              >
                {newlyCreatedKey}
              </code>
              <button
                type="button"
                className="ult-btn ult-btn-primary"
                onClick={() => copyText('newKey', newlyCreatedKey)}
              >
                {copiedId === 'newKey' ? <Check size={12} /> : <Copy size={12} />}
                <span>{copiedId === 'newKey' ? 'Copied' : 'Copy Key'}</span>
              </button>
            </div>
          </section>
        )}

        {/* Two-column: Create Key + Client Snippets */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(420px, 1fr))', gap: 16 }}>
          <form className="ult-card" onSubmit={handleCreateKey} style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            <div className="ult-section-title">
              <Plus size={14} style={{ color: 'var(--indigo-400)' }} />
              <span>Generate OpenAI-Compatible API Key</span>
            </div>

            <div className="ult-field">
              <label>Key Name / Harness</label>
              <input
                className="ult-input"
                value={keyName}
                onChange={(e) => setKeyName(e.target.value)}
                placeholder="Cursor, Cline, OpenCode, Python SDK..."
                required
              />
            </div>

            <div className="ult-field">
              <label>Rate Limit (Requests / Minute)</label>
              <input
                className="ult-input"
                type="number"
                min={1}
                max={10000}
                value={rateLimit}
                onChange={(e) => setRateLimit(Number(e.target.value) || 60)}
              />
            </div>

            <div className="ult-field">
              <label>Allowed Models (leave unselected to allow all loaded models)</label>
              {loadedModels.length === 0 ? (
                <div className="ult-muted" style={{ fontSize: 12 }}>
                  No models loaded yet — key will apply to all models you load in Parameters.
                </div>
              ) : (
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                  {loadedModels.map((m) => {
                    const active = selectedModels.includes(m.id);
                    return (
                      <button
                        type="button"
                        key={m.id}
                        className={`ult-btn ${active ? 'ult-btn-primary' : ''}`}
                        style={{ height: 26, fontSize: 11.5, fontFamily: 'var(--font-mono)' }}
                        onClick={() =>
                          setSelectedModels((prev) =>
                            active ? prev.filter((x) => x !== m.id) : [...prev, m.id]
                          )
                        }
                      >
                        {m.id}
                      </button>
                    );
                  })}
                </div>
              )}
            </div>

            <button type="submit" className="ult-btn ult-btn-primary" disabled={creating} style={{ marginTop: 4 }}>
              <KeyRound size={12} />
              <span>{creating ? 'Generating...' : 'Generate sk-ult-... Key'}</span>
            </button>
          </form>

          <section className="ult-card" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <div className="ult-section-title">
                <Terminal size={14} style={{ color: 'var(--indigo-400)' }} />
                <span>Connect Other Harnesses</span>
              </div>
              <div style={{ display: 'flex', gap: 4 }}>
                {(['curl', 'python', 'ide'] as const).map((tab) => (
                  <button
                    key={tab}
                    type="button"
                    className={`board-subview-btn ${snippetTab === tab ? 'active' : ''}`}
                    onClick={() => setSnippetTab(tab)}
                  >
                    {tab === 'ide' ? 'Cursor / Cline' : tab}
                  </button>
                ))}
              </div>
            </div>

            <pre className="ult-log-box" style={{ flex: 1, minHeight: 165, margin: 0 }}>
              {snippets[snippetTab]}
            </pre>

            <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
              <button
                type="button"
                className="ult-btn"
                onClick={() => copyText('snippet', snippets[snippetTab])}
              >
                {copiedId === 'snippet' ? <Check size={12} /> : <Copy size={12} />}
                <span>{copiedId === 'snippet' ? 'Copied Snippet' : 'Copy Snippet'}</span>
              </button>
            </div>
          </section>
        </div>

        {/* Active Keys Table */}
        <section className="ult-card">
          <div className="ult-section-header">
            <div className="ult-section-title">
              <span>Issued API Keys ({state?.keys.length ?? 0})</span>
            </div>
            <span className="ult-muted" style={{ fontFamily: 'var(--font-mono)', fontSize: 11.5 }}>
              SHA-256 hashed at rest · Sliding-window RPM limiter
            </span>
          </div>

          {!state || state.keys.length === 0 ? (
            <div className="ult-muted">No API keys created yet. Generate one above to expose your local models.</div>
          ) : (
            <table className="ult-table">
              <thead>
                <tr>
                  <th>Name</th>
                  <th>Key Prefix</th>
                  <th>Allowed Models</th>
                  <th>RPM Limit</th>
                  <th>Requests</th>
                  <th>Status</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {state.keys.map((k) => (
                  <tr key={k.id}>
                    <td style={{ fontWeight: 500 }}>{k.name}</td>
                    <td style={{ fontFamily: 'var(--font-mono)', fontSize: 12 }}>{k.prefix}</td>
                    <td style={{ fontFamily: 'var(--font-mono)', fontSize: 12 }}>
                      {k.allowed_models.length ? k.allowed_models.join(', ') : 'All loaded'}
                    </td>
                    <td style={{ fontFamily: 'var(--font-mono)' }}>{k.rate_limit_rpm}/m</td>
                    <td style={{ fontFamily: 'var(--font-mono)' }}>{k.request_count}</td>
                    <td>
                      <span className={`ult-pill ${k.revoked ? 'red' : 'green'}`}>
                        {k.revoked ? 'Revoked' : 'Active'}
                      </span>
                    </td>
                    <td>
                      <div style={{ display: 'flex', gap: 6 }}>
                        {!k.revoked && (
                          <button
                            type="button"
                            className="ult-btn"
                            style={{ height: 26 }}
                            onClick={async () => {
                              await ultApi.revokeApiKey(k.id);
                              await refresh();
                              onToast(`Revoked key "${k.name}"`);
                            }}
                          >
                            <Ban size={11} />
                            <span>Revoke</span>
                          </button>
                        )}
                        <button
                          type="button"
                          className="ult-btn ult-btn-danger"
                          style={{ height: 26 }}
                          onClick={async () => {
                            await ultApi.deleteApiKey(k.id);
                            await refresh();
                            onToast(`Deleted key "${k.name}"`);
                          }}
                        >
                          <Trash2 size={11} />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </section>

        {/* Live Gateway Tester */}
        <section className="ult-card">
          <div className="ult-section-header">
            <div className="ult-section-title">
              <Play size={14} style={{ color: '#79E6A9' }} />
              <span>Live OpenAI Endpoint Tester</span>
            </div>
            <span className="ult-muted">Verifies `/v1/models` and `/v1/chat/completions` right now</span>
          </div>

          <div className="ult-field-grid" style={{ marginBottom: 10 }}>
            <div className="ult-field">
              <label>Bearer API Key</label>
              <input
                className="ult-input"
                value={testKey}
                onChange={(e) => setTestKey(e.target.value)}
                placeholder="sk-ult-..."
              />
            </div>
            <div className="ult-field">
              <label>Test Prompt</label>
              <input
                className="ult-input"
                value={testPrompt}
                onChange={(e) => setTestPrompt(e.target.value)}
              />
            </div>
          </div>

          <div style={{ display: 'flex', gap: 8 }}>
            <button type="button" className="ult-btn" disabled={testRunning} onClick={() => void runLiveTest('models')}>
              <Play size={12} />
              <span>Test GET /v1/models</span>
            </button>
            <button
              type="button"
              className="ult-btn ult-btn-primary"
              disabled={testRunning || loadedModels.length === 0}
              onClick={() => void runLiveTest('chat')}
            >
              <Play size={12} />
              <span>Test POST /v1/chat/completions ({sampleModel})</span>
            </button>
          </div>

          {testOutput && (
            <pre className="ult-log-box" style={{ marginTop: 10, maxHeight: 200 }}>
              {testOutput}
            </pre>
          )}
        </section>
      </div>
    </div>
  );
}
