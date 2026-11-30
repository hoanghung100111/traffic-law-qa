'use client';

import Script from 'next/script';
import { useCallback, useEffect, useRef, useState } from 'react';

const clientId = process.env.NEXT_PUBLIC_GOOGLE_CLIENT_ID;

export default function ChatWidget() {
  const [open, setOpen] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const [token, setToken] = useState('');
  const tokenRef = useRef('');
  const googleButton = useRef(null);
  const [googleReady, setGoogleReady] = useState(false);
  const [sessions, setSessions] = useState([]);
  const [sessionCursor, setSessionCursor] = useState(null);
  const [session, setSession] = useState('');
  const [messages, setMessages] = useState([]);
  const [messageCursor, setMessageCursor] = useState(null);
  const [query, setQuery] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  const request = useCallback(async (path, credentials, options = {}) => {
    const response = await fetch(`/api/chat/${path}`, {
      ...options, headers: { Authorization: `Bearer ${credentials}`, 'Content-Type': 'application/json' },
      cache: 'no-store',
    });
    if (!response.ok) throw new Error(response.status === 401 ? 'Phiên đăng nhập hết hạn. Vui lòng đăng nhập lại.' : 'Không thể tải dữ liệu chat. Vui lòng thử lại.');
    return response.status === 204 ? null : response.json();
  }, []);

  const signIn = useCallback(async ({ credential }) => {
    tokenRef.current = credential;
    setToken(credential); setSession(''); setMessages([]); setSessions([]); setSessionCursor(null); setMessageCursor(null); setError('');
    try {
      const data = await request('sessions/page', credential);
      if (tokenRef.current === credential) { setSessions(data.items); setSessionCursor(data.next_cursor); }
    } catch (failure) { if (tokenRef.current === credential) setError(failure.message); }
  }, [request]);

  useEffect(() => {
    if (!open || token || !googleReady || !clientId || !googleButton.current) return;
    window.google.accounts.id.initialize({ client_id: clientId, callback: signIn });
    window.google.accounts.id.renderButton(googleButton.current, { theme: 'outline', size: 'large', text: 'signin_with' });
  }, [open, token, googleReady, signIn]);

  function signOut() {
    tokenRef.current = '';
    window.google?.accounts.id.disableAutoSelect();
    setToken(''); setSessions([]); setSessionCursor(null); setSession(''); setMessages([]); setMessageCursor(null); setQuery(''); setError('');
  }

  async function selectSession(id) {
    const credentials = token;
    setBusy(true); setError('');
    try {
      const data = await request(`sessions/${id}/messages/page`, credentials);
      if (tokenRef.current === credentials) { setSession(id); setMessages(data.items); setMessageCursor(data.next_cursor); }
    } catch (failure) { if (tokenRef.current === credentials) setError(failure.message); }
    finally { setBusy(false); }
  }

  async function createSession() {
    const credentials = token;
    setBusy(true); setError('');
    try {
      const data = await request('sessions', credentials, { method: 'POST', body: JSON.stringify({ title: 'Cuộc trò chuyện mới' }) });
      if (tokenRef.current === credentials) { setSessions(previous => [data, ...previous]); setSession(data.id); setMessages([]); setMessageCursor(null); }
    } catch (failure) { if (tokenRef.current === credentials) setError(failure.message); }
    finally { setBusy(false); }
  }

  async function loadMoreSessions() {
    if (!sessionCursor || busy) return;
    const credentials = token;
    setBusy(true); setError('');
    try {
      const data = await request(`sessions/page?cursor=${encodeURIComponent(sessionCursor)}`, credentials);
      if (tokenRef.current === credentials) {
        setSessions(previous => [...previous, ...data.items.filter(item => !previous.some(existing => existing.id === item.id))]);
        setSessionCursor(data.next_cursor);
      }
    } catch (failure) { if (tokenRef.current === credentials) setError(failure.message); }
    finally { setBusy(false); }
  }

  async function loadOlderMessages() {
    if (!session || !messageCursor || busy) return;
    const credentials = token;
    const currentSession = session;
    setBusy(true); setError('');
    try {
      const data = await request(`sessions/${currentSession}/messages/page?cursor=${encodeURIComponent(messageCursor)}`, credentials);
      if (tokenRef.current === credentials) { setMessages(previous => [...data.items, ...previous]); setMessageCursor(data.next_cursor); }
    } catch (failure) { if (tokenRef.current === credentials) setError(failure.message); }
    finally { setBusy(false); }
  }

  async function renameSession() {
    const current = sessions.find(item => item.id === session);
    const title = window.prompt('Tên cuộc trò chuyện', current?.title || '');
    if (title === null || !title.trim() || !session) return;
    const credentials = token;
    setBusy(true); setError('');
    try {
      const updated = await request(`sessions/${session}`, credentials, { method: 'PATCH', body: JSON.stringify({ title: title.trim() }) });
      if (tokenRef.current === credentials) setSessions(previous => previous.map(item => item.id === updated.id ? { ...item, title: updated.title } : item));
    } catch (failure) { if (tokenRef.current === credentials) setError(failure.message); }
    finally { setBusy(false); }
  }

  async function deleteSession() {
    if (!session || !window.confirm('Xóa cuộc trò chuyện và toàn bộ tin nhắn?')) return;
    const credentials = token;
    const deleted = session;
    setBusy(true); setError('');
    try {
      await request(`sessions/${deleted}`, credentials, { method: 'DELETE' });
      if (tokenRef.current === credentials) { setSessions(previous => previous.filter(item => item.id !== deleted)); setSession(''); setMessages([]); setMessageCursor(null); }
    } catch (failure) { if (tokenRef.current === credentials) setError(failure.message); }
    finally { setBusy(false); }
  }

  async function send(event) {
    event.preventDefault();
    const text = query.trim();
    if (!text || !session || busy) return;
    const credentials = token;
    const currentSession = session;
    setBusy(true); setError('');
    try {
      const data = await request(`sessions/${currentSession}/messages`, credentials, { method: 'POST', body: JSON.stringify({ query: text }) });
      if (tokenRef.current === credentials) {
        setMessages(previous => [...previous, { id: crypto.randomUUID(), role: 'user', content: text }, { id: crypto.randomUUID(), role: 'assistant', content: data.answer, citations: data.citations }]);
        setQuery('');
      }
    } catch (failure) { if (tokenRef.current === credentials) setError(failure.message); }
    finally { setBusy(false); }
  }

  return <>
    {clientId && <Script src="https://accounts.google.com/gsi/client" strategy="afterInteractive" onLoad={() => setGoogleReady(true)} onError={() => setError('Không tải được Google Sign-In.')} />}
    {!open && <button className="chat-launcher" onClick={() => setOpen(true)} aria-label="Mở cửa sổ chat">✦ <span>Trò chuyện</span></button>}
    {open && <section className={`chat-widget ${expanded ? 'chat-expanded' : ''}`} aria-label="Trò chuyện luật giao thông">
      <header className="chat-header"><div><strong>Trợ lý giao thông</strong><span>Tra cứu cùng căn cứ pháp lý</span></div><div className="chat-controls"><button type="button" onClick={() => setExpanded(!expanded)} aria-label={expanded ? 'Thu nhỏ cửa sổ chat' : 'Phóng to cửa sổ chat'}>{expanded ? '⤡' : '⤢'}</button><button type="button" onClick={() => setOpen(false)} aria-label="Đóng cửa sổ chat">×</button></div></header>
      {!token ? <div className="chat-signin"><span className="chat-badge">§</span><h2>Tiếp tục cuộc trò chuyện</h2><p>Đăng nhập để lưu và xem lại các cuộc trò chuyện của bạn.</p>{clientId ? <div ref={googleButton}/> : <p className="chat-error">Đăng nhập chưa được cấu hình.</p>}<p className="chat-muted">Đăng nhập bằng mã email đang được chuẩn bị.</p></div> : <div className="chat-body"><aside className="chat-history"><div className="history-top"><strong>Lịch sử</strong><button type="button" onClick={createSession} disabled={busy}>+ Mới</button></div><div className="history-list">{sessions.length === 0 && <p>Chưa có cuộc trò chuyện.</p>}{sessions.map(item => <button type="button" key={item.id} className={session === item.id ? 'active' : ''} onClick={() => selectSession(item.id)} disabled={busy}>{item.title}</button>)}{sessionCursor && <button type="button" className="load-more" onClick={loadMoreSessions} disabled={busy}>Xem th?m</button>}</div><button type="button" className="signout" onClick={signOut}>Đăng xuất</button></aside><div className="chat-conversation">{session && <div className="chat-session-actions"><button type="button" onClick={renameSession} disabled={busy}>Đổi tên</button><button type="button" onClick={deleteSession} disabled={busy}>Xóa</button></div>}<div className="chat-messages" aria-live="polite">{messageCursor && <button type="button" className="load-more" onClick={loadOlderMessages} disabled={busy}>Xem tin nh?n tr??c</button>}{!session && <div className="chat-empty"><strong>Bắt đầu tra cứu</strong><p>Chọn “Mới” để tạo một cuộc trò chuyện.</p></div>}{session && messages.length === 0 && <div className="chat-empty"><strong>Bạn muốn tìm hiểu điều gì?</strong><p>Mô tả phương tiện, hành vi và thời điểm để có kết quả phù hợp hơn.</p></div>}{messages.map(message => <div className={`chat-message ${message.role}`} key={message.id}><span>{message.role === 'user' ? 'Bạn' : 'Trợ lý'}</span><p>{message.content}</p>{message.citations?.length > 0 && <ul>{message.citations.map((citation, index) => <li key={`${citation}-${index}`}>{citation}</li>)}</ul>}</div>)}</div>{error && <p className="chat-error" role="alert">{error}</p>}<form className="chat-compose" onSubmit={send}><label className="sr-only" htmlFor="chat-question">Câu hỏi của bạn</label><textarea id="chat-question" rows={2} maxLength={2000} value={query} onChange={event => setQuery(event.target.value)} disabled={!session || busy} placeholder="Nhập câu hỏi về giao thông…"/><button type="submit" disabled={!session || !query.trim() || busy}>{busy ? 'Đang xử lý…' : 'Gửi'}</button></form><p className="chat-note">Đối chiếu văn bản chính thức trước khi áp dụng.</p></div></div>}
    </section>}
  </>;
}
