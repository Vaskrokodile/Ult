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
    window.setTimeout(() => setCopiedId((cur) => (cur === id ? null : cur)), 1600);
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
      onToast('Generated API key');
    } catch (err) {
      onToast(`Error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setCreating(false);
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
        setTestOutput(`HTTP ${res.status} (${Math.round(performance.now() - t0)} ms)\n${await res.text()}`);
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
        setTestOutput(`HTTP ${res.status} (${Math.round(performance.now() - t0)} ms)\n${await res.text()}`);
      }
      await refresh();
    } catch (err) {
      setTestOutput(String(err));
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
  -d '{"model": "${sampleModel}", "messages": [{"role": "user", "content": "Hello!"}], "stream": true}'`,
    python: `from openai import OpenAI

client = OpenAI(base_url="${baseUrl}", api_key="${activeKeyPlaceholder}")
resp = client.chat.completions.create(
    model="${sampleModel}",
    messages=[{"role": "user", "content": "Hello from local ult!"}],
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
    <div className="t3-page">
      <div className="t3-page-inner">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', flexWrap: 'wrap', gap: 12 }}>
          <div>
            <h1 className="t3-page-title">API Keys</h1>
            <p className="t3-page-sub">
              OpenAI-compatible <code>/v1</code> endpoint to use your loaded local models in Cursor, Cline, OpenCode, or any SDK.
            </p>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <div
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 8,
                padding: '0 10px',
                height: 32,
                borderRadius: 8,
                border: '1px solid var(--border-strong)',
                background: 'var(--surface)',
                fontFamily: 'var(--font-mono)',
                fontSize: 12,
              }}
            >
              <span>{baseUrl}</span>
              <button type="button" className="t3-icon-btn" style={{ width: 22, height: 22 }} onClick={() => copyText('base', baseUrl)}>
                {copiedId === 'base' ? <Check size={12} /> : <Copy size={12} />}
              </button>
            </div>
            <button
              type="button"
              className={`t3-btn ${state?.require_auth ? '' : 't3-btn-danger'}`}
              onClick={async () => {
                if (!state) return;
                await ultApi.updateApiKeySettings(!state.require_auth);
                await refresh();
              }}
            >
              {state?.require_auth ? <ShieldCheck size={13} /> : <ShieldAlert size={13} />}
              <span>{state?.require_auth ? 'Auth Required' : 'Open Loopback'}</span>
            </button>
            <button type="button" className="t3-btn" onClick={() => void refresh()}>
              <RefreshCw size={12} className={loading ? 'spin' : ''} />
            </button>
          </div>
        </div>

        {newlyCreatedKey && (
          <section className="t3-card" style={{ borderColor: 'color-mix(in srgb, var(--green) 45%, transparent)' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
              <span style={{ fontSize: 12.5, fontWeight: 600, color: 'var(--green)' }}>
                API Key created — copy it now (only SHA-256 hash is stored on disk)
              </span>
              <button type="button" className="t3-btn" style={{ height: 24 }} onClick={() => setNewlyCreatedKey(null)}>
                Dismiss
              </button>
            </div>
            <div style={{ display: 'flex', gap: 8 }}>
              <code className="t3-input" style={{ display: 'flex', alignItems: 'center', fontFamily: 'var(--font-mono)', overflowX: 'auto' }}>
                {newlyCreatedKey}
              </code>
              <button type="button" className="t3-btn t3-btn-primary" onClick={() => copyText('new', newlyCreatedKey)}>
                {copiedId === 'new' ? <Check size={12} /> : <Copy size={12} />}
                <span>Copy</span>
              </button>
            </div>
          </section>
        )}

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(380px, 1fr))', gap: 16 }}>
          <form className="t3-card" onSubmit={handleCreateKey} style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            <div style={{ fontWeight: 600, fontSize: 14, display: 'flex', alignItems: 'center', gap: 7 }}>
              <Plus size={14} />
              <span>Generate API Key</span>
            </div>
            <div className="t3-field">
              <label>Client / Harness Name</label>
              <input className="t3-input" value={keyName} onChange={(e) => setKeyName(e.target.value)} required />
            </div>
            <div className="t3-field">
              <label>Rate Limit (Requests / Minute)</label>
              <input className="t3-input" type="number" min={1} max={10000} value={rateLimit} onChange={(e) => setRateLimit(Number(e.target.value) || 60)} />
            </div>
            <div className="t3-field">
              <label>Allowed Models (empty = all loaded)</label>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                {loadedModels.length === 0 ? (
                  <span style={{ fontSize: 12, color: 'var(--fg-muted)' }}>Applies to all models loaded in Parameters.</span>
                ) : (
                  loadedModels.map((m) => {
                    const active = selectedModels.includes(m.id);
                    return (
                      <button
                        type="button"
                        key={m.id}
                        className={`t3-btn ${active ? 't3-btn-primary' : ''}`}
                        style={{ height: 26, fontSize: 11.5, fontFamily: 'var(--font-mono)' }}
                        onClick={() =>
                          setSelectedModels((prev) => (active ? prev.filter((x) => x !== m.id) : [...prev, m.id]))
                        }
                      >
                        {m.id}
                      </button>
                    );
                  })
                )}
              </div>
            </div>
            <button type="submit" className="t3-btn t3-btn-primary" disabled={creating}>
              <KeyRound size={12} />
              <span>{creating ? 'Generating...' : 'Generate sk-ult-... Key'}</span>
            </button>
          </form>

          <section className="t3-card" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <div style={{ fontWeight: 600, fontSize: 14, display: 'flex', alignItems: 'center', gap: 7 }}>
                <Terminal size={14} />
                <span>Client Snippets</span>
              </div>
              <div className="t3-seg">
                {(['curl', 'python', 'ide'] as const).map((tab) => (
                  <button
                    key={tab}
                    type="button"
                    className={`t3-seg-btn ${snippetTab === tab ? 'active' : ''}`}
                    onClick={() => setSnippetTab(tab)}
                  >
                    {tab === 'ide' ? 'Cursor / Cline' : tab}
                  </button>
                ))}
              </div>
            </div>
            <pre className="t3-log" style={{ flex: 1, margin: 0 }}>{snippets[snippetTab]}</pre>
            <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
              <button type="button" className="t3-btn" onClick={() => copyText('snip', snippets[snippetTab])}>
                {copiedId === 'snip' ? <Check size={12} /> : <Copy size={12} />}
                <span>Copy</span>
              </button>
            </div>
          </section>
        </div>

        <section className="t3-card">
          <div style={{ fontWeight: 600, fontSize: 14, marginBottom: 12 }}>Issued Keys ({state?.keys.length ?? 0})</div>
          {!state || state.keys.length === 0 ? (
            <div style={{ fontSize: 12.5, color: 'var(--fg-muted)' }}>No API keys issued yet.</div>
          ) : (
            <table className="t3-table">
              <thead>
                <tr>
                  <th>Name</th>
                  <th>Prefix</th>
                  <th>Models</th>
                  <th>RPM</th>
                  <th>Requests</th>
                  <th>Status</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {state.keys.map((k) => (
                  <tr key={k.id}>
                    <td style={{ fontWeight: 500, color: 'var(--fg)' }}>{k.name}</td>
                    <td style={{ fontFamily: 'var(--font-mono)', fontSize: 12 }}>{k.prefix}</td>
                    <td style={{ fontFamily: 'var(--font-mono)', fontSize: 11.5 }}>{k.allowed_models.length ? k.allowed_models.join(', ') : 'All'}</td>
                    <td style={{ fontFamily: 'var(--font-mono)' }}>{k.rate_limit_rpm}/m</td>
                    <td style={{ fontFamily: 'var(--font-mono)' }}>{k.request_count}</td>
                    <td><span className={`t3-pill ${k.revoked ? 'red' : 'green'}`}>{k.revoked ? 'Revoked' : 'Active'}</span></td>
                    <td>
                      <div style={{ display: 'flex', gap: 6 }}>
                        {!k.revoked && (
                          <button
                            type="button"
                            className="t3-btn"
                            style={{ height: 26 }}
                            onClick={async () => {
                              await ultApi.revokeApiKey(k.id);
                              await refresh();
                            }}
                          >
                            <Ban size={11} />
                          </button>
                        )}
                        <button
                          type="button"
                          className="t3-btn t3-btn-danger"
                          style={{ height: 26 }}
                          onClick={async () => {
                            await ultApi.deleteApiKey(k.id);
                            await refresh();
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

        <section className="t3-card" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div style={{ fontWeight: 600, fontSize: 14 }}>Live Gateway Tester</div>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
            <input className="t3-input" value={testKey} onChange={(e) => setTestKey(e.target.value)} placeholder="Bearer sk-ult-..." />
            <input className="t3-input" value={testPrompt} onChange={(e) => setTestPrompt(e.target.value)} />
          </div>
          <div style={{ display: 'flex', gap: 8 }}>
            <button type="button" className="t3-btn" disabled={testRunning} onClick={() => void runLiveTest('models')}>
              <Play size={12} />
              <span>GET /v1/models</span>
            </button>
            <button type="button" className="t3-btn t3-btn-primary" disabled={testRunning || loadedModels.length === 0} onClick={() => void runLiveTest('chat')}>
              <Play size={12} />
              <span>POST /v1/chat/completions ({sampleModel})</span>
            </button>
          </div>
          {testOutput && <pre className="t3-log" style={{ margin: 0 }}>{testOutput}</pre>}
        </section>
      </div>
    </div>
  );
}
