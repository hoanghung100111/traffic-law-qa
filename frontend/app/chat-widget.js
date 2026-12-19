'use client';

import Script from 'next/script';
import { useCallback, useEffect, useRef, useState } from 'react';
import LegalMarkdown from './legal-markdown';

const clientId = process.env.NEXT_PUBLIC_GOOGLE_CLIENT_ID;

export default function ChatWidget() {
  const [open, setOpen] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const [token, setToken] = useState('');
  const tokenRef = useRef('');
  const googleButton = useRef(null);
  const messagesBoxRef = useRef(null);
  const shouldStickBottomRef = useRef(true);
  const [googleReady, setGoogleReady] = useState(false);
  const [sessions, setSessions] = useState([]);
  const [sessionCursor, setSessionCursor] = useState(null);
  const [session, setSession] = useState('');
  const [messages, setMessages] = useState([]);
  const [messageCursor, setMessageCursor] = useState(null);
  const [query, setQuery] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [failedDraft, setFailedDraft] = useState(null);
  const [dialog, setDialog] = useState(null);
  const [renameInput, setRenameInput] = useState('');

  const request = useCallback(async (path, credentials, options = {}) => {
    const extraHeaders = options.headers || {};
    const response = await fetch(`/api/chat/${path}`, {
      ...options,
      headers: {
        Authorization: `Bearer ${credentials}`,
        'Content-Type': 'application/json',
        ...extraHeaders,
      },
      cache: 'no-store',
    });
    if (!response.ok) {
      throw new Error(
        response.status === 401
          ? 'Phiên đăng nhập hết hạn. Vui lòng đăng nhập lại.'
          : 'Không thể tải dữ liệu chat. Vui lòng thử lại.'
      );
    }
    return response.status === 204 ? null : response.json();
  }, []);

  const handleScroll = useCallback(() => {
    const el = messagesBoxRef.current;
    if (!el) return;
    shouldStickBottomRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 72;
  }, []);

  useEffect(() => {
    const el = messagesBoxRef.current;
    if (el && shouldStickBottomRef.current) {
      el.scrollTop = el.scrollHeight;
    }
  }, [messages]);

  const signIn = useCallback(
    async ({ credential }) => {
      tokenRef.current = credential;
      setToken(credential);
      setSession('');
      setMessages([]);
      setSessions([]);
      setSessionCursor(null);
      setMessageCursor(null);
      setError('');
      setFailedDraft(null);
      try {
        const data = await request('sessions/page', credential);
        if (tokenRef.current === credential) {
          setSessions(data.items);
          setSessionCursor(data.next_cursor);
        }
      } catch (failure) {
        if (tokenRef.current === credential) setError(failure.message);
      }
    },
    [request]
  );

  useEffect(() => {
    if (!open || token || !googleReady || !clientId || !googleButton.current) return;
    window.google.accounts.id.initialize({ client_id: clientId, callback: signIn });
    window.google.accounts.id.renderButton(googleButton.current, {
      theme: 'outline',
      size: 'large',
      text: 'signin_with',
    });
  }, [open, token, googleReady, signIn]);

  function signOut() {
    tokenRef.current = '';
    window.google?.accounts.id.disableAutoSelect();
    setToken('');
    setSessions([]);
    setSessionCursor(null);
    setSession('');
    setMessages([]);
    setMessageCursor(null);
    setQuery('');
    setError('');
    setFailedDraft(null);
  }

  async function selectSession(id) {
    const credentials = token;
    setBusy(true);
    setError('');
    setFailedDraft(null);
    shouldStickBottomRef.current = true;
    try {
      const data = await request(`sessions/${id}/messages/page`, credentials);
      if (tokenRef.current === credentials) {
        setSession(id);
        setMessages(data.items);
        setMessageCursor(data.next_cursor);
      }
    } catch (failure) {
      if (tokenRef.current === credentials) setError(failure.message);
    } finally {
      setBusy(false);
    }
  }

  async function createSession() {
    const credentials = token;
    setBusy(true);
    setError('');
    setFailedDraft(null);
    try {
      const data = await request('sessions', credentials, {
        method: 'POST',
        body: JSON.stringify({ title: 'Cuộc trò chuyện mới' }),
      });
      if (tokenRef.current === credentials) {
        setSessions(previous => [data, ...previous]);
        setSession(data.id);
        setMessages([]);
        setMessageCursor(null);
      }
    } catch (failure) {
      if (tokenRef.current === credentials) setError(failure.message);
    } finally {
      setBusy(false);
    }
  }

  async function loadMoreSessions() {
    if (!sessionCursor || busy) return;
    const credentials = token;
    setBusy(true);
    setError('');
    try {
      const data = await request(
        `sessions/page?cursor=${encodeURIComponent(sessionCursor)}`,
        credentials
      );
      if (tokenRef.current === credentials) {
        setSessions(previous => [
          ...previous,
          ...data.items.filter(item => !previous.some(existing => existing.id === item.id)),
        ]);
        setSessionCursor(data.next_cursor);
      }
    } catch (failure) {
      if (tokenRef.current === credentials) setError(failure.message);
    } finally {
      setBusy(false);
    }
  }

  async function loadOlderMessages() {
    if (!session || !messageCursor || busy) return;
    const credentials = token;
    const currentSession = session;
    shouldStickBottomRef.current = false;
    setBusy(true);
    setError('');
    try {
      const data = await request(
        `sessions/${currentSession}/messages/page?cursor=${encodeURIComponent(messageCursor)}`,
        credentials
      );
      if (tokenRef.current === credentials) {
        setMessages(previous => [...data.items, ...previous]);
        setMessageCursor(data.next_cursor);
      }
    } catch (failure) {
      if (tokenRef.current === credentials) setError(failure.message);
    } finally {
      setBusy(false);
    }
  }

  function openRenameDialog() {
    if (!session) return;
    const current = sessions.find(item => item.id === session);
    setRenameInput(current?.title || '');
    setDialog({ type: 'rename' });
  }

  async function confirmRename(event) {
    event.preventDefault();
    const cleaned = renameInput.trim();
    if (!cleaned || !session) return;
    const credentials = token;
    setDialog(null);
    setBusy(true);
    setError('');
    try {
      const updated = await request(`sessions/${session}`, credentials, {
        method: 'PATCH',
        body: JSON.stringify({ title: cleaned }),
      });
      if (tokenRef.current === credentials) {
        setSessions(previous =>
          previous.map(item => (item.id === updated.id ? { ...item, title: updated.title } : item))
        );
      }
    } catch (failure) {
      if (tokenRef.current === credentials) setError(failure.message);
    } finally {
      setBusy(false);
    }
  }

  function openDeleteDialog() {
    if (!session) return;
    setDialog({ type: 'delete' });
  }

  async function confirmDelete() {
    if (!session) return;
    const credentials = token;
    const deleted = session;
    setDialog(null);
    setBusy(true);
    setError('');
    try {
      await request(`sessions/${deleted}`, credentials, { method: 'DELETE' });
      if (tokenRef.current === credentials) {
        setSessions(previous => previous.filter(item => item.id !== deleted));
        setSession('');
        setMessages([]);
        setMessageCursor(null);
      }
    } catch (failure) {
      if (tokenRef.current === credentials) setError(failure.message);
    } finally {
      setBusy(false);
    }
  }

  async function submitExchange(text, existingIdempotencyKey = null) {
    if (!text || !session || busy) return;
    const credentials = token;
    const currentSession = session;
    const idemKey = existingIdempotencyKey || crypto.randomUUID().replace(/-/g, '');
    const optimisticId = `opt-${idemKey}`;

    shouldStickBottomRef.current = true;
    setBusy(true);
    setError('');
    setFailedDraft(null);
    if (!existingIdempotencyKey) {
      setQuery('');
      setMessages(prev => [...prev, { id: optimisticId, role: 'user', content: text }]);
    }

    try {
      const data = await request(`sessions/${currentSession}/messages`, credentials, {
        method: 'POST',
        headers: { 'Idempotency-Key': idemKey },
        body: JSON.stringify({ query: text }),
      });
      if (tokenRef.current === credentials) {
        setMessages(previous => [
          ...previous.filter(m => m.id !== `err-${idemKey}`),
          {
            id: `asst-${idemKey}`,
            role: 'assistant',
            content: data.answer,
            citations: data.citations,
          },
        ]);
      }
    } catch (failure) {
      if (tokenRef.current === credentials) {
        setError(failure.message);
        setFailedDraft({ text, idemKey });
      }
    } finally {
      setBusy(false);
    }
  }

  function send(event) {
    event.preventDefault();
    submitExchange(query.trim());
  }

  return (
    <>
      {clientId && (
        <Script
          src="https://accounts.google.com/gsi/client"
          strategy="afterInteractive"
          onLoad={() => setGoogleReady(true)}
          onError={() => setError('Không tải được Google Sign-In.')}
        />
      )}
      {!open && (
        <button className="chat-launcher" onClick={() => setOpen(true)} aria-label="Mở cửa sổ chat">
          ✦ <span>Trò chuyện</span>
        </button>
      )}
      {open && (
        <section
          className={`chat-widget ${expanded ? 'chat-expanded' : ''}`}
          aria-label="Trò chuyện luật giao thông"
        >
          <header className="chat-header">
            <div>
              <strong>Trợ lý giao thông</strong>
              <span>Tra cứu cùng căn cứ pháp lý (Hiệu lực 01/01/2025)</span>
            </div>
            <div className="chat-controls">
              <button
                type="button"
                onClick={() => setExpanded(!expanded)}
                aria-label={expanded ? 'Thu nhỏ cửa sổ chat' : 'Phóng to cửa sổ chat'}
              >
                {expanded ? '⤡' : '⤢'}
              </button>
              <button type="button" onClick={() => setOpen(false)} aria-label="Đóng cửa sổ chat">
                ×
              </button>
            </div>
          </header>
          {!token ? (
            <div className="chat-signin">
              <span className="chat-badge">§</span>
              <h2>Tiếp tục cuộc trò chuyện</h2>
              <p>Đăng nhập để lưu và xem lại các cuộc trò chuyện của bạn.</p>
              {clientId ? (
                <div ref={googleButton} />
              ) : (
                <p className="chat-error">Đăng nhập chưa được cấu hình.</p>
              )}
              <p className="chat-muted">Lịch sử được cô lập riêng biệt theo tài khoản của bạn.</p>
            </div>
          ) : (
            <div className="chat-body">
              <aside className="chat-history">
                <div className="history-top">
                  <strong>Lịch sử</strong>
                  <button type="button" onClick={createSession} disabled={busy}>
                    + Mới
                  </button>
                </div>
                <div className="history-list">
                  {sessions.length === 0 && <p>Chưa có cuộc trò chuyện.</p>}
                  {sessions.map(item => (
                    <button
                      type="button"
                      key={item.id}
                      className={session === item.id ? 'active' : ''}
                      onClick={() => selectSession(item.id)}
                      disabled={busy}
                    >
                      {item.title}
                    </button>
                  ))}
                  {sessionCursor && (
                    <button
                      type="button"
                      className="load-more"
                      onClick={loadMoreSessions}
                      disabled={busy}
                    >
                      Xem thêm
                    </button>
                  )}
                </div>
                <button type="button" className="signout" onClick={signOut}>
                  Đăng xuất
                </button>
              </aside>
              <div className="chat-conversation">
                {session && (
                  <div className="chat-session-actions">
                    <button type="button" onClick={openRenameDialog} disabled={busy}>
                      Đổi tên
                    </button>
                    <button type="button" onClick={openDeleteDialog} disabled={busy}>
                      Xóa
                    </button>
                  </div>
                )}
                <div
                  className="chat-messages"
                  ref={messagesBoxRef}
                  onScroll={handleScroll}
                  aria-live="polite"
                >
                  {messageCursor && (
                    <button
                      type="button"
                      className="load-more"
                      onClick={loadOlderMessages}
                      disabled={busy}
                    >
                      Xem tin nhắn trước
                    </button>
                  )}
                  {!session && (
                    <div className="chat-empty">
                      <strong>Bắt đầu tra cứu</strong>
                      <p>Chọn “+ Mới” để tạo một cuộc trò chuyện.</p>
                    </div>
                  )}
                  {session && messages.length === 0 && (
                    <div className="chat-empty">
                      <strong>Bạn muốn tìm hiểu điều gì?</strong>
                      <p>Mô tả phương tiện, hành vi và thời điểm để có kết quả phù hợp hơn.</p>
                    </div>
                  )}
                  {messages.map(message => (
                    <div className={`chat-message ${message.role}`} key={message.id}>
                      <span>{message.role === 'user' ? 'Bạn' : 'Trợ lý'}</span>
                      <div className="chat-bubble">
                        {message.role === 'assistant' ? (
                          <LegalMarkdown text={message.content} />
                        ) : (
                          message.content
                        )}
                      </div>
                      {message.citations?.length > 0 && (
                        <ul className="chat-cites">
                          {message.citations.map((citation, index) => (
                            <li key={`${citation}-${index}`}>{citation}</li>
                          ))}
                        </ul>
                      )}
                    </div>
                  ))}
                </div>
                {error && (
                  <div className="chat-error" role="alert">
                    <span>{error} </span>
                    {failedDraft && !busy && (
                      <button
                        type="button"
                        onClick={() => submitExchange(failedDraft.text, failedDraft.idemKey)}
                      >
                        Thử lại không trùng lặp
                      </button>
                    )}
                  </div>
                )}
                <form className="chat-compose" onSubmit={send}>
                  <label className="sr-only" htmlFor="chat-question">
                    Câu hỏi của bạn
                  </label>
                  <textarea
                    id="chat-question"
                    rows={2}
                    maxLength={2000}
                    value={query}
                    onChange={event => setQuery(event.target.value)}
                    onKeyDown={event => {
                      if (event.key === 'Enter' && !event.shiftKey) {
                        event.preventDefault();
                        submitExchange(query.trim());
                      }
                    }}
                    disabled={!session || busy}
                    placeholder="Nhập câu hỏi về giao thông (Enter để gửi)…"
                  />
                  <button type="submit" disabled={!session || !query.trim() || busy}>
                    {busy ? 'Đang xử lý…' : 'Gửi'}
                  </button>
                </form>
                <p className="chat-note">Đối chiếu văn bản chính thức trước khi áp dụng.</p>
              </div>
              {dialog?.type === 'rename' && (
                <div
                  className="chat-dialog-backdrop"
                  onKeyDown={e => e.key === 'Escape' && setDialog(null)}
                >
                  <form
                    className="chat-dialog"
                    role="dialog"
                    aria-modal="true"
                    aria-labelledby="rename-dialog-title"
                    onSubmit={confirmRename}
                  >
                    <h3 id="rename-dialog-title">Đổi tên cuộc trò chuyện</h3>
                    <label className="sr-only" htmlFor="rename-session-input">
                      Tên cuộc trò chuyện mới
                    </label>
                    <input
                      id="rename-session-input"
                      type="text"
                      maxLength={120}
                      value={renameInput}
                      onChange={e => setRenameInput(e.target.value)}
                      autoFocus
                      required
                    />
                    <div className="chat-dialog-actions">
                      <button type="button" onClick={() => setDialog(null)}>
                        Hủy
                      </button>
                      <button type="submit" className="primary-confirm" disabled={!renameInput.trim()}>
                        Lưu tên mới
                      </button>
                    </div>
                  </form>
                </div>
              )}
              {dialog?.type === 'delete' && (
                <div
                  className="chat-dialog-backdrop"
                  onKeyDown={e => e.key === 'Escape' && setDialog(null)}
                >
                  <div
                    className="chat-dialog"
                    role="dialog"
                    aria-modal="true"
                    aria-labelledby="delete-dialog-title"
                  >
                    <h3 id="delete-dialog-title">Xác nhận xóa cuộc trò chuyện</h3>
                    <p>Toàn bộ lịch sử tin nhắn trong phiên này sẽ bị xóa vĩnh viễn.</p>
                    <div className="chat-dialog-actions">
                      <button type="button" onClick={() => setDialog(null)} autoFocus>
                        Hủy
                      </button>
                      <button type="button" className="danger-confirm" onClick={confirmDelete}>
                        Xóa phiên
                      </button>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}
        </section>
      )}
    </>
  );
}
