'use client';

import { useEffect, useRef, useState } from 'react';
import ChatWidget from './chat-widget';
import LegalMarkdown from './legal-markdown';
import { consumeSsePostStream } from './sse-client';

const suggestions = [
  'Đi xe máy vượt đèn đỏ bị xử phạt như thế nào?',
  'Không đội mũ bảo hiểm khi đi xe máy bị phạt bao nhiêu?',
  'So sánh mức phạt vượt đèn đỏ giữa xe máy và xe ô tô?',
];

const STAGE_LABELS = {
  retrieving: 'Đang đối chiếu điều khoản pháp lý và căn cứ liên quan…',
  synthesizing: 'Đã xác định căn cứ, đang tổng hợp nội dung trả lời…',
};

const PIPELINE_STEPS = [
  { id: 'classify', label: '01 Phân tích' },
  { id: 'retrieving', label: '02 Truy xuất 837 điều khoản' },
  { id: 'synthesizing', label: '03 Kiểm chứng căn cứ' },
  { id: 'streaming', label: '04 Trả lời trực tiếp' },
];

const FEEDBACK_REASONS = [
  { id: 'wrong_fine', label: 'Sai mức phạt' },
  { id: 'wrong_citation', label: 'Sai điều khoản' },
  { id: 'outdated', label: 'Văn bản cũ' },
  { id: 'incomplete', label: 'Thiếu chi tiết' },
];

export default function Home() {
  const [question, setQuestion] = useState('');
  const [result, setResult] = useState(null);
  const [stageText, setStageText] = useState('');
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [theme, setTheme] = useState('light');
  const [copied, setCopied] = useState(false);
  const [feedback, setFeedback] = useState(null);
  const [feedbackReasonOpen, setFeedbackReasonOpen] = useState(false);
  const [pipelineStage, setPipelineStage] = useState('');
  const [activeCitation, setActiveCitation] = useState('');
  const inputRef = useRef(null);
  const citationsRef = useRef(null);
  const abortRef = useRef(null);
  const rafRef = useRef(null);
  const textBufferRef = useRef('');

  useEffect(() => {
    const saved = window.localStorage.getItem('tlqa-theme');
    const prefersDark = window.matchMedia?.('(prefers-color-scheme: dark)').matches;
    const initial = saved || (prefersDark ? 'dark' : 'light');
    setTheme(initial);
    document.documentElement.setAttribute('data-theme', initial);
    return () => {
      abortRef.current?.abort();
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
    };
  }, []);

  function toggleTheme() {
    const next = theme === 'dark' ? 'light' : 'dark';
    setTheme(next);
    document.documentElement.setAttribute('data-theme', next);
    window.localStorage.setItem('tlqa-theme', next);
  }

  function stopGeneration() {
    abortRef.current?.abort();
    abortRef.current = null;
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    setLoading(false);
    setStageText('');
    setResult(prev => (prev ? { ...prev, interrupted: true } : prev));
  }

  async function runQuery(rawQuery) {
    const query = rawQuery.trim();
    if (!query || loading) return;

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    textBufferRef.current = '';

    setError('');
    setCopied(false);
    setFeedback(null);
    setFeedbackReasonOpen(false);
    setActiveCitation('');
    setPipelineStage('classify');
    setLoading(true);
    setStageText('Đang phân tích câu hỏi và kiểm tra bộ nhớ đệm…');
    setResult({
      submittedQuery: query,
      answer: '',
      citations: [],
      cache_hit: false,
      query_class: '',
      difficulty: null,
      ttft_ms: null,
      latency_ms: null,
      verification_status: 'streaming',
      interrupted: false,
    });

    const clientStartedAt = performance.now();
    let clientFirstTokenRecorded = false;

    const scheduleFlush = () => {
      if (rafRef.current) return;
      rafRef.current = requestAnimationFrame(() => {
        rafRef.current = null;
        const snapshot = textBufferRef.current;
        setResult(prev => (prev ? { ...prev, answer: snapshot } : prev));
      });
    };

    try {
      await consumeSsePostStream('/api/query/stream', { query }, {
        signal: controller.signal,
        onEvent(type, data) {
          if (type === 'progress') {
            setPipelineStage(data.stage || 'retrieving');
            setStageText(STAGE_LABELS[data.stage] || 'Đang xử lý…');
          } else if (type === 'metadata') {
            setPipelineStage('synthesizing');
            setResult(prev =>
              prev
                ? {
                    ...prev,
                    citations: Array.isArray(data.citations) ? data.citations : [],
                    cache_hit: Boolean(data.cache_hit),
                    query_class: data.query_class || '',
                    difficulty: data.difficulty || null,
                  }
                : prev
            );
          } else if (type === 'delta' && typeof data.content === 'string') {
            if (!clientFirstTokenRecorded) {
              clientFirstTokenRecorded = true;
              const clientTtft = Math.round(performance.now() - clientStartedAt);
              setPipelineStage('streaming');
              setStageText('');
              setResult(prev => (prev ? { ...prev, ttft_ms: clientTtft } : prev));
            }
            textBufferRef.current += data.content;
            scheduleFlush();
          } else if (type === 'error') {
            setError(data.message || 'Kết nối bị gián đoạn giữa chừng.');
            setResult(prev => (prev ? { ...prev, interrupted: true, answer: textBufferRef.current } : prev));
          } else if (type === 'done') {
            if (rafRef.current) {
              cancelAnimationFrame(rafRef.current);
              rafRef.current = null;
            }
            const finalText = textBufferRef.current;
            setStageText('');
            setResult(prev =>
              prev
                ? {
                    ...prev,
                    answer: finalText,
                    latency_ms: typeof data.latency_ms === 'number' ? Math.round(data.latency_ms) : null,
                    verification_status: data.verification_status || 'verified',
                  }
                : prev
            );
          }
        },
      });
    } catch (failure) {
      if (failure?.name === 'AbortError') return;
      setStageText('');
      const msg =
        failure?.status === 429
          ? 'Bạn đã gửi quá nhiều yêu cầu trong thời gian ngắn. Vui lòng thử lại sau ít giây.'
          : 'Chưa thể tra cứu lúc này. Vui lòng thử lại.';
      setError(msg);
      setResult(prev => (prev && prev.answer ? { ...prev, interrupted: true } : null));
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
        setLoading(false);
        setStageText('');
        setPipelineStage('');
      }
    }
  }

  async function submitFeedback(rating, reason = null) {
    setFeedback(rating);
    if (rating === 'up' || reason) setFeedbackReasonOpen(false);
    try {
      await fetch('/api/feedback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          rating,
          reason,
          query_preview: (result?.submittedQuery || '').slice(0, 200),
        }),
      });
    } catch {}
  }

  function handleSubmit(event) {
    event.preventDefault();
    runQuery(question);
  }

  return (
    <>
      <header className="topbar">
        <div className="topbar-inner">
          <a className="brand" href="/" aria-label="Trang chủ tra cứu luật giao thông">
            <span className="brand-mark">§</span>
            <span>
              Luật giao thông<small>TRA CỨU PHÁP LUẬT</small>
            </span>
          </a>
          <div className="topbar-right">
            <span className="header-note">Luật 35, 36/2024/QH15 · Nghị định 168/2024/NĐ-CP (Hiệu lực 01/01/2025)</span>
            <button
              type="button"
              className="theme-toggle"
              onClick={toggleTheme}
              aria-label={theme === 'dark' ? 'Chuyển sang giao diện sáng' : 'Chuyển sang giao diện tối'}
            >
              {theme === 'dark' ? '☀ Sáng' : '☾ Tối'}
            </button>
          </div>
        </div>
      </header>
      <main className="layout">
        <section className="intro">
          <span className="eyebrow">TRA CỨU CÓ CĂN CỨ</span>
          <h1>
            Hiểu quy định.<br />
            <em>Vững vàng trên đường.</em>
          </h1>
          <p>Đặt câu hỏi về giao thông đường bộ và nhận phản hồi trực tuyến kèm điều khoản xác thực.</p>
        </section>
        <div className="workspace">
          <section className="search-panel" aria-labelledby="form-title">
            <div className="panel-heading">
              <div>
                <span className="section-label">BẮT ĐẦU TỪ ĐÂY</span>
                <h2 id="form-title">Bạn cần tìm hiểu điều gì?</h2>
              </div>
              <span className="icon" aria-hidden="true">✳</span>
            </div>
            <form onSubmit={handleSubmit}>
              <label htmlFor="question">Câu hỏi của bạn</label>
              <textarea
                id="question"
                ref={inputRef}
                value={question}
                onChange={event => setQuestion(event.target.value)}
                onKeyDown={event => {
                  if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
                    event.preventDefault();
                    runQuery(question);
                  }
                }}
                maxLength={2000}
                rows={4}
                required
                placeholder="Ví dụ: Đi xe máy không đội mũ bảo hiểm bị xử phạt như thế nào?"
              />
              <div className="form-footer">
                <span>Viết rõ loại phương tiện và tình huống để tìm căn cứ phù hợp (Ctrl+Enter để gửi).</span>
                <div className="action-row">
                  {loading ? (
                    <button type="button" className="stop-button" onClick={stopGeneration}>
                      Dừng tạo
                    </button>
                  ) : (
                    <button type="submit" className="primary-button" disabled={!question.trim()}>
                      Tra cứu
                    </button>
                  )}
                </div>
              </div>
            </form>
            <div className="suggestions">
              <span>Gợi ý câu hỏi</span>
              <div>
                {suggestions.map(text => (
                  <button
                    type="button"
                    className="suggestion"
                    key={text}
                    onClick={() => {
                      setQuestion(text);
                      inputRef.current?.focus();
                    }}
                  >
                    {text}
                  </button>
                ))}
              </div>
            </div>
          </section>
          <aside className="side-panel">
            <span className="section-label">LƯU Ý KHI TRA CỨU</span>
            <h2>
              Mỗi tình huống<br />
              đều có chi tiết riêng.
            </h2>
            <p>Mức xử lý thay đổi theo phương tiện, nồng độ cồn, tốc độ, thời điểm và tình tiết tăng nặng.</p>
            <div className="side-divider" />
            <div className="side-item">
              <span>01</span>
              <p>
                <strong>Mô tả cụ thể</strong>
                <br />
                Đề cập rõ xe máy hay ô tô, mức vi phạm và thời điểm áp dụng.
              </p>
            </div>
            <div className="side-item">
              <span>02</span>
              <p>
                <strong>Kiểm tra hiệu lực</strong>
                <br />
                Cơ sở dữ liệu áp dụng văn bản có hiệu lực từ ngày 01/01/2025.
              </p>
            </div>
          </aside>
        </div>

        <div aria-live="polite" role="status">
          {loading && pipelineStage && (
            <div className="pipeline-stepper" aria-label="Tiến trình xử lý RAG">
              {PIPELINE_STEPS.map((step, idx) => {
                const activeIdx = PIPELINE_STEPS.findIndex(s => s.id === pipelineStage);
                const stateClass =
                  idx < activeIdx
                    ? 'step-pill step-pill-done'
                    : idx === activeIdx
                      ? 'step-pill step-pill-active'
                      : 'step-pill';
                return (
                  <span key={step.id} style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
                    <span className={stateClass}>{step.label}</span>
                    {idx < PIPELINE_STEPS.length - 1 && <span className="step-sep">→</span>}
                  </span>
                );
              })}
            </div>
          )}
          {stageText && <p className="status-progress">{stageText}</p>}
          {error && (
            <div className="error-banner">
              <p className="message error">{error}</p>
              {question.trim() && !loading && (
                <button type="button" className="retry-button" onClick={() => runQuery(question)}>
                  Thử lại an toàn
                </button>
              )}
            </div>
          )}
        </div>

        {result && (result.answer || result.citations.length > 0) && (
          <section className="result" aria-labelledby="result-title">
            <div className="result-heading">
              <div>
                <span className="section-label">KẾT QUẢ TRA CỨU</span>
                <h2 id="result-title">Thông tin liên quan</h2>
              </div>
              <div className="result-badges">
                {result.interrupted ? (
                  <span className="badge-warning">Phản hồi chưa hoàn chỉnh</span>
                ) : (
                  <span className="result-status">
                    {result.cache_hit ? 'Kết quả đã lưu' : loading ? 'Đang truyền trực tiếp…' : 'Đã kiểm chứng căn cứ'}
                  </span>
                )}
                {result.ttft_ms !== null && (
                  <span className="metric-pill" title="Thời gian nhận token đầu tiên tại trình duyệt">
                    TTFT {result.ttft_ms} ms
                  </span>
                )}
              </div>
            </div>
            <p className="result-query">{result.submittedQuery}</p>
            <div className="answer">
              <LegalMarkdown
                text={result.answer}
                onCitationClick={chip => {
                  setActiveCitation(chip);
                  citationsRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
                }}
              />
              {loading && result.answer && <span className="streaming-cursor" aria-hidden="true" />}
            </div>
            {!loading && result.answer && (
              <div className="answer-toolbar" role="toolbar" aria-label="Thao tác với câu trả lời">
                <button
                  type="button"
                  className="toolbar-btn"
                  onClick={async () => {
                    try {
                      await navigator.clipboard?.writeText(result.answer);
                      setCopied(true);
                      setTimeout(() => setCopied(false), 2000);
                    } catch {}
                  }}
                >
                  {copied ? '✓ Đã sao chép' : 'Sao chép'}
                </button>
                <button
                  type="button"
                  className="toolbar-btn"
                  onClick={() => runQuery(result.submittedQuery)}
                >
                  ↻ Tạo lại
                </button>
                <button
                  type="button"
                  className={`toolbar-btn${feedback === 'up' ? ' toolbar-btn-active' : ''}`}
                  onClick={() => submitFeedback('up')}
                  aria-pressed={feedback === 'up'}
                >
                  👍 Hữu ích
                </button>
                <button
                  type="button"
                  className={`toolbar-btn${feedback === 'down' ? ' toolbar-btn-active' : ''}`}
                  onClick={() => {
                    setFeedback('down');
                    setFeedbackReasonOpen(true);
                  }}
                  aria-pressed={feedback === 'down'}
                >
                  👎 Chưa chính xác
                </button>
                {feedback && !feedbackReasonOpen && (
                  <span className="toolbar-note">Đã ghi nhận phản hồi vào hệ thống đánh giá.</span>
                )}
                {feedbackReasonOpen && (
                  <div className="feedback-reasons">
                    <span>Vấn đề gặp phải:</span>
                    {FEEDBACK_REASONS.map(r => (
                      <button
                        key={r.id}
                        type="button"
                        className="toolbar-btn"
                        onClick={() => submitFeedback('down', r.id)}
                      >
                        {r.label}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}
            {result.citations.length > 0 && (
              <details className="citations-details" open ref={citationsRef}>
                <summary>
                  Căn cứ pháp lý xác thực ({result.citations.length}) · Hiệu lực 01/01/2025
                </summary>
                <ul>
                  {result.citations.map((citation, index) => {
                    const highlighted =
                      activeCitation &&
                      citation.toLowerCase().includes(activeCitation.toLowerCase());
                    return (
                      <li
                        key={`${citation}-${index}`}
                        className={highlighted ? 'citation-highlighted' : undefined}
                      >
                        {citation}
                      </li>
                    );
                  })}
                </ul>
              </details>
            )}
          </section>
        )}
      </main>
      <footer>
        <div>
          <span>§ &nbsp; Luật giao thông</span>
          <p>Thông tin phục vụ tra cứu nhanh. Hãy đối chiếu văn bản chính thức tại thời điểm áp dụng.</p>
        </div>
      </footer>
      <ChatWidget />
    </>
  );
}
