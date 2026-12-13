import { NextResponse } from 'next/server';

const sessionId = '[a-f0-9]{32}';
const sessionPath = new RegExp(`^sessions/${sessionId}$`);
const messagesPath = new RegExp(`^sessions/${sessionId}/messages$`);
const messagePagePath = new RegExp(`^sessions/${sessionId}/messages/page$`);
const MAX_BYTES = 16_384;

async function forward(request, context) {
  const origin = request.headers.get('origin');
  if (origin && origin !== request.nextUrl.origin) return NextResponse.json({ error: 'Forbidden' }, { status: 403 });
  const { path } = await context.params;
  const endpoint = path.join('/');
  const permitted = (endpoint === 'sessions' && ['GET', 'POST'].includes(request.method)) ||
    (endpoint === 'sessions/page' && request.method === 'GET') ||
    (sessionPath.test(endpoint) && ['PATCH', 'DELETE'].includes(request.method)) ||
    (messagesPath.test(endpoint) && ['GET', 'POST'].includes(request.method)) ||
    (messagePagePath.test(endpoint) && request.method === 'GET');
  if (!permitted) return NextResponse.json({ error: 'Not found' }, { status: 404 });
  const authorization = request.headers.get('authorization');
  if (!authorization?.startsWith('Bearer ') || authorization.length > 8200) return NextResponse.json({ error: 'Authentication required' }, { status: 401 });
  const backend = process.env.BACKEND_URL;
  if (!backend) return NextResponse.json({ error: 'Service unavailable' }, { status: 503 });
  const params = request.nextUrl.searchParams;
  const isPage = endpoint === 'sessions/page' || messagePagePath.test(endpoint);
  if ([...params.keys()].some(key => !isPage || !['cursor', 'limit'].includes(key)) ||
      params.getAll('cursor').length > 1 || params.getAll('limit').length > 1) {
    return NextResponse.json({ error: 'Invalid query parameters' }, { status: 400 });
  }
  let body;
  if (request.method === 'POST' || request.method === 'PATCH') {
    if (request.headers.get('content-type')?.split(';', 1)[0].trim().toLowerCase() !== 'application/json') return NextResponse.json({ error: 'Unsupported content type' }, { status: 415 });
    const reader = request.body?.getReader();
    if (!reader) return NextResponse.json({ error: 'Invalid request' }, { status: 400 });
    const decoder = new TextDecoder();
    let length = 0;
    body = '';
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      length += value.byteLength;
      if (length > MAX_BYTES) { await reader.cancel(); return NextResponse.json({ error: 'Request too large' }, { status: 413 }); }
      body += decoder.decode(value, { stream: true });
    }
    body += decoder.decode();
  }
  try {
    const target = new URL(`/chat/${endpoint}`, backend);
    target.search = params.toString();
    const outHeaders = { Authorization: authorization, 'Content-Type': 'application/json' };
    const idemKey = request.headers.get('idempotency-key');
    if (idemKey && /^[A-Za-z0-9._-]{1,128}$/.test(idemKey)) {
      outHeaders['Idempotency-Key'] = idemKey;
    }
    const response = await fetch(target, {
      method: request.method, headers: outHeaders,
      body, cache: 'no-store', signal: AbortSignal.timeout(65_000),
    });
    if (!response.ok) return NextResponse.json({ error: response.status === 401 ? 'Authentication required' : 'Request failed' }, { status: response.status });
    if (response.status === 204) return new NextResponse(null, { status: 204, headers: { 'Cache-Control': 'no-store' } });
    return NextResponse.json(await response.json(), { status: response.status, headers: { 'Cache-Control': 'no-store' } });
  } catch { return NextResponse.json({ error: 'Service unavailable' }, { status: 503 }); }
}

export const GET = forward;
export const POST = forward;
export const PATCH = forward;
export const DELETE = forward;
