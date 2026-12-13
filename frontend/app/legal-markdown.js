'use client';

import { memo } from 'react';

const INLINE_TOKEN_RE =
  /(\*\*[^*]+\*\*|`[^`]+`|\b(?:Điều\s+\d{1,3}(?:\s+Khoản\s+\d{1,2})?|168\/2024\/NĐ-CP|36\/2024\/QH15|35\/2024\/QH15)\b)/g;

function renderInline(text) {
  const parts = text.split(INLINE_TOKEN_RE);
  return parts.map((part, idx) => {
    if (!part) return null;
    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      return <strong key={idx}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith('`') && part.endsWith('`') && part.length > 2) {
      return <code key={idx}>{part.slice(1, -1)}</code>;
    }
    if (/^(?:Điều\s+\d|168\/2024\/NĐ-CP|36\/2024\/QH15|35\/2024\/QH15)/.test(part)) {
      return (
        <span key={idx} className="legal-cite-chip">
          {part}
        </span>
      );
    }
    return part;
  });
}

const BlockRenderer = memo(function BlockRenderer({ block }) {
  const trimmed = block.trim();
  if (!trimmed) return null;

  const lines = trimmed.split('\n');
  const isList = lines.every(line => /^(?:•|-|\*|\d+\.)\s+/.test(line.trim()));
  if (isList) {
    return (
      <ul className="md-list">
        {lines.map((line, i) => (
          <li key={i}>{renderInline(line.trim().replace(/^(?:•|-|\*|\d+\.)\s+/, ''))}</li>
        ))}
      </ul>
    );
  }

  if (lines.length === 1 && /^#{1,3}\s+/.test(trimmed)) {
    return <h4 className="md-heading">{renderInline(trimmed.replace(/^#{1,3}\s+/, ''))}</h4>;
  }

  return (
    <p className="md-paragraph">
      {lines.map((line, i) => (
        <span key={i}>
          {renderInline(line)}
          {i < lines.length - 1 ? <br /> : null}
        </span>
      ))}
    </p>
  );
});

export default function LegalMarkdown({ text }) {
  if (!text) return null;
  const blocks = text.split(/\n{2,}/);
  return (
    <div className="legal-markdown">
      {blocks.map((block, index) => (
        <BlockRenderer key={`${index}-${block.length}`} block={block} />
      ))}
    </div>
  );
}
