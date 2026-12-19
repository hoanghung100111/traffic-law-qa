'use client';

import { memo } from 'react';

const INLINE_TOKEN_RE =
  /(\*\*[^*]+\*\*|`[^`]+`|\b(?:Điều\s+\d{1,3}(?:\s+Khoản\s+\d{1,2})?|168\/2024\/NĐ-CP|36\/2024\/QH15|35\/2024\/QH15)\b)/g;

function renderInline(text, onCitationClick) {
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
      if (onCitationClick) {
        return (
          <button
            key={idx}
            type="button"
            className="legal-cite-chip legal-cite-button"
            onClick={() => onCitationClick(part)}
            title="Xem căn cứ pháp lý tương ứng"
          >
            {part}
          </button>
        );
      }
      return (
        <span key={idx} className="legal-cite-chip">
          {part}
        </span>
      );
    }
    return part;
  });
}

function parseTableCells(line) {
  return line
    .trim()
    .replace(/^\|/, '')
    .replace(/\|$/, '')
    .split('|')
    .map(cell => cell.trim());
}

function isMarkdownTable(lines) {
  if (lines.length < 2) return false;
  const header = lines[0].trim();
  const sep = lines[1].trim();
  if (!header.includes('|') || !sep.includes('|')) return false;
  return /^\|?[\s:-]+(?:\|[\s:-]+)+\|?$/.test(sep);
}

const BlockRenderer = memo(function BlockRenderer({ block, onCitationClick }) {
  const trimmed = block.trim();
  if (!trimmed) return null;

  const lines = trimmed.split('\n');
  if (isMarkdownTable(lines)) {
    const headers = parseTableCells(lines[0]);
    const rows = lines.slice(2).filter(l => l.includes('|')).map(parseTableCells);
    return (
      <div className="md-table-wrap">
        <table className="md-table">
          <thead>
            <tr>
              {headers.map((cell, i) => (
                <th key={i}>{renderInline(cell, onCitationClick)}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, rIdx) => (
              <tr key={rIdx}>
                {headers.map((_, cIdx) => (
                  <td key={cIdx}>{renderInline(row[cIdx] || '', onCitationClick)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  }

  const isList = lines.every(line => /^(?:•|-|\*|\d+\.)\s+/.test(line.trim()));
  if (isList) {
    return (
      <ul className="md-list">
        {lines.map((line, i) => (
          <li key={i}>{renderInline(line.trim().replace(/^(?:•|-|\*|\d+\.)\s+/, ''), onCitationClick)}</li>
        ))}
      </ul>
    );
  }

  if (lines.length === 1 && /^#{1,3}\s+/.test(trimmed)) {
    return <h4 className="md-heading">{renderInline(trimmed.replace(/^#{1,3}\s+/, ''), onCitationClick)}</h4>;
  }

  return (
    <p className="md-paragraph">
      {lines.map((line, i) => (
        <span key={i}>
          {renderInline(line, onCitationClick)}
          {i < lines.length - 1 ? <br /> : null}
        </span>
      ))}
    </p>
  );
});

export default function LegalMarkdown({ text, onCitationClick }) {
  if (!text) return null;
  const blocks = text.split(/\n{2,}/);
  return (
    <div className="legal-markdown">
      {blocks.map((block, index) => (
        <BlockRenderer key={index} block={block} onCitationClick={onCitationClick} />
      ))}
    </div>
  );
}
