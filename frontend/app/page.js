'use client';

import { useRef, useState } from 'react';
import ChatWidget from './chat-widget';

const suggestions = [
  'Đi xe máy vượt đèn đỏ bị xử phạt như thế nào?',
  'Không đội mũ bảo hiểm khi đi xe máy bị phạt bao nhiêu?',
  'Không có giấy phép lái xe máy bị xử lý ra sao?',
];

export default function Home() {
  const [question, setQuestion] = useState('');
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const input = useRef(null);

  async function search(event) {
    event.preventDefault();
    const query = question.trim();
    if (!query || loading) return;
    setError('');
    setResult(null);
    setLoading(true);
    try {
      const response = await fetch('/api/query', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query }),
      });
      if (!response.ok) throw new Error('unavailable');
      const data = await response.json();
      if (typeof data.answer !== 'string' || !Array.isArray(data.citations)) throw new Error('invalid');
      setResult({ ...data, submittedQuery: query });
    } catch {
      setError('Chưa thể tra cứu lúc này. Vui lòng thử lại sau.');
    } finally {
      setLoading(false);
    }
  }

  return <>
    <header className="topbar"><div className="topbar-inner"><a className="brand" href="/" aria-label="Trang chủ tra cứu luật giao thông"><span className="brand-mark">§</span><span>Luật giao thông<small>TRA CỨU PHÁP LUẬT</small></span></a><span className="header-note">Cơ sở dữ liệu pháp lý Việt Nam</span></div></header>
    <main className="layout"><section className="intro"><span className="eyebrow">TRA CỨU CÓ CĂN CỨ</span><h1>Hiểu quy định.<br/><em>Vững vàng trên đường.</em></h1><p>Đặt câu hỏi về giao thông đường bộ và xem các điều khoản liên quan trong cơ sở dữ liệu.</p></section>
      <div className="workspace"><section className="search-panel" aria-labelledby="form-title"><div className="panel-heading"><div><span className="section-label">BẮT ĐẦU TỪ ĐÂY</span><h2 id="form-title">Bạn cần tìm hiểu điều gì?</h2></div><span className="icon" aria-hidden="true">✳</span></div>
        <form onSubmit={search}><label htmlFor="question">Câu hỏi của bạn</label><textarea id="question" ref={input} value={question} onChange={event => setQuestion(event.target.value)} maxLength={2000} rows={4} required placeholder="Ví dụ: Đi xe máy không đội mũ bảo hiểm bị xử phạt như thế nào?"/><div className="form-footer"><span>Viết rõ loại phương tiện và tình huống để tìm căn cứ phù hợp.</span><button type="submit" className="primary-button" disabled={loading || !question.trim()}>{loading ? 'Đang tra cứu…' : 'Tra cứu'}</button></div></form>
        <div className="suggestions"><span>Gợi ý câu hỏi</span><div>{suggestions.map(text => <button type="button" className="suggestion" key={text} onClick={() => { setQuestion(text); input.current?.focus(); }}>{text}</button>)}</div></div>
      </section><aside className="side-panel"><span className="section-label">LƯU Ý KHI TRA CỨU</span><h2>Mỗi tình huống<br/>đều có chi tiết riêng.</h2><p>Mức xử lý có thể thay đổi theo phương tiện, hành vi, thời điểm và các tình tiết liên quan.</p><div className="side-divider"/><div className="side-item"><span>01</span><p><strong>Mô tả cụ thể</strong><br/>Đề cập loại xe, hành vi và thời điểm xảy ra.</p></div><div className="side-item"><span>02</span><p><strong>Kiểm tra căn cứ</strong><br/>Đối chiếu điều khoản và hiệu lực văn bản trước khi áp dụng.</p></div></aside></div>
      <div aria-live="polite" role="status">{loading && <p className="message">Đang tìm thông tin liên quan…</p>}{error && <p className="message error">{error}</p>}</div>
      {result && <section className="result" aria-labelledby="result-title"><div className="result-heading"><div><span className="section-label">KẾT QUẢ TRA CỨU</span><h2 id="result-title">Thông tin liên quan</h2></div><span className="result-status">{result.cache_hit ? 'Kết quả đã lưu' : 'Tra cứu mới'}</span></div><p className="result-query">{result.submittedQuery}</p><div className="answer">{result.answer}</div>{result.citations.length > 0 && <><h3>Căn cứ được dẫn</h3><ul>{result.citations.map((citation, index) => <li key={`${citation}-${index}`}>{citation}</li>)}</ul></>}</section>}
    </main><footer><div><span>§ &nbsp; Luật giao thông</span><p>Thông tin phục vụ tra cứu. Hãy đối chiếu văn bản chính thức và hiệu lực tại thời điểm áp dụng.</p></div></footer><ChatWidget/>
  </>;
}
