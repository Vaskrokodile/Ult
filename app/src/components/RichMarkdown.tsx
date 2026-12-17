import { memo, useMemo, useState } from 'react';
import katex from 'katex';
import 'katex/dist/katex.min.css';
import { Check, Copy } from 'lucide-react';

interface RichMarkdownProps {
  content: string;
}

type Segment =
  | { kind: 'code'; lang: string; body: string }
  | { kind: 'display_math'; tex: string }
  | { kind: 'text'; body: string };

function renderKatex(tex: string, displayMode: boolean): string {
  try {
    return katex.renderToString(tex.trim(), {
      displayMode,
      throwOnError: false,
      strict: false,
      trust: false,
    });
  } catch {
    return tex;
  }
}

function splitBlocks(raw: string): Segment[] {
  const segments: Segment[] = [];
  const blockRegex = /```([a-zA-Z0-9_-]*)\n([\s\S]*?)```|\$\$([\s\S]*?)\$\$|\\\[([\s\S]*?)\\\]/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null = blockRegex.exec(raw);

  while (match !== null) {
    if (match.index > lastIndex) {
      segments.push({ kind: 'text', body: raw.slice(lastIndex, match.index) });
    }
    if (match[2] !== undefined) {
      segments.push({ kind: 'code', lang: match[1] || 'text', body: match[2].replace(/\n$/, '') });
    } else if (match[3] !== undefined) {
      segments.push({ kind: 'display_math', tex: match[3] });
    } else if (match[4] !== undefined) {
      segments.push({ kind: 'display_math', tex: match[4] });
    }
    lastIndex = blockRegex.lastIndex;
    match = blockRegex.exec(raw);
  }

  if (lastIndex < raw.length) {
    segments.push({ kind: 'text', body: raw.slice(lastIndex) });
  }
  return segments;
}

function renderInline(line: string, keyPrefix: string) {
  const inlineRegex = /(`[^`]+`|\*\*[^*]+\*\*|\$[^$\n]+\$|\\\([^)]+\\\))/g;
  const parts: React.ReactNode[] = [];
  let last = 0;
  let m: RegExpExecArray | null = inlineRegex.exec(line);
  let idx = 0;

  while (m !== null) {
    if (m.index > last) {
      parts.push(line.slice(last, m.index));
    }
    const token = m[0];
    const k = `${keyPrefix}-${idx++}`;
    if (token.startsWith('`') && token.endsWith('`')) {
      parts.push(
        <code key={k} className="ws-code-pill">
          {token.slice(1, -1)}
        </code>
      );
    } else if (token.startsWith('**') && token.endsWith('**')) {
      parts.push(
        <strong key={k} style={{ color: '#F4F5F7', fontWeight: 600 }}>
          {token.slice(2, -2)}
        </strong>
      );
    } else if (token.startsWith('$') && token.endsWith('$')) {
      parts.push(
        <span
          key={k}
          className="math-inline"
          dangerouslySetInnerHTML={{ __html: renderKatex(token.slice(1, -1), false) }}
        />
      );
    } else if (token.startsWith('\\(') && token.endsWith('\\)')) {
      parts.push(
        <span
          key={k}
          className="math-inline"
          dangerouslySetInnerHTML={{ __html: renderKatex(token.slice(2, -2), false) }}
        />
      );
    } else {
      parts.push(token);
    }
    last = inlineRegex.lastIndex;
    m = inlineRegex.exec(line);
  }

  if (last < line.length) {
    parts.push(line.slice(last));
  }
  return parts;
}

function CodeBlock({ lang, body }: { lang: string; body: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <div className="rmd-code-wrap">
      <div className="rmd-code-head">
        <span>{lang}</span>
        <button
          type="button"
          className="rmd-copy-btn"
          onClick={() => {
            navigator.clipboard?.writeText(body).catch(() => {});
            setCopied(true);
            window.setTimeout(() => setCopied(false), 1500);
          }}
        >
          {copied ? <Check size={11} color="#2DD484" /> : <Copy size={11} />}
          <span>{copied ? 'Copied' : 'Copy'}</span>
        </button>
      </div>
      <pre className="rmd-code-pre">
        <code>{body}</code>
      </pre>
    </div>
  );
}

export const RichMarkdown = memo(function RichMarkdown({ content }: RichMarkdownProps) {
  const blocks = useMemo(() => splitBlocks(content), [content]);

  return (
    <div className="rmd-root">
      {blocks.map((seg, i) => {
        if (seg.kind === 'code') {
          return <CodeBlock key={i} lang={seg.lang} body={seg.body} />;
        }
        if (seg.kind === 'display_math') {
          return (
            <div
              key={i}
              className="math-block"
              dangerouslySetInnerHTML={{ __html: renderKatex(seg.tex, true) }}
            />
          );
        }
        const lines = seg.body.split('\n');
        return (
          <div key={i} className="rmd-text-block">
            {lines.map((line, li) => {
              const trimmed = line.trim();
              if (!trimmed) return <div key={li} style={{ height: 6 }} />;
              if (trimmed.startsWith('### ')) {
                return (
                  <h4 key={li} className="rmd-h4">
                    {renderInline(trimmed.slice(4), `${i}-${li}`)}
                  </h4>
                );
              }
              if (trimmed.startsWith('## ')) {
                return (
                  <h3 key={li} className="rmd-h3">
                    {renderInline(trimmed.slice(3), `${i}-${li}`)}
                  </h3>
                );
              }
              if (trimmed.startsWith('- ') || trimmed.startsWith('* ')) {
                return (
                  <div key={li} className="rmd-li">
                    <span className="rmd-bullet" />
                    <span>{renderInline(trimmed.slice(2), `${i}-${li}`)}</span>
                  </div>
                );
              }
              return (
                <p key={li} className="ws-assistant-text">
                  {renderInline(line, `${i}-${li}`)}
                </p>
              );
            })}
          </div>
        );
      })}
    </div>
  );
});
