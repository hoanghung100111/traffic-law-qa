import { NextResponse } from 'next/server';
import { readLimitedBody } from './read-limited-body.js';

const MAX_QUERY_LENGTH = 2_000;

export async function POST(request) {
  const origin = request.headers.get('origin');
  if (origin && origin !== request.nextUrl.origin) return NextResponse.json({ error: 'Forbidden' }, { status: 403 });
  const contentType = request.headers.get('content-type')?.split(';', 1)[0].trim().toLowerCase();
  if (contentType !== 'application/json') return NextResponse.json({ error: 'Unsupported content type' }, { status: 415 });
  let payload;
  try { payload = await readLimitedBody(request); }
  catch (error) { return NextResponse.json({ error: 'Invalid request' }, { status: error instanceof RangeError ? 413 : 400 }); }
  if (!payload || typeof payload.query !== 'string' || !payload.query.trim() || payload.query.length > MAX_QUERY_LENGTH || Object.keys(payload).some(key => key !== 'query')) {
    return NextResponse.json({ error: 'Invalid query' }, { status: 400 });
  }
  const backend = process.env.BACKEND_URL;
  if (!backend) return NextResponse.json({ error: 'Service unavailable' }, { status: 503 });
  try {
    const reqHeaders = { 'Content-Type': 'application/json' };
    const reqId = request.headers.get('x-request-id');
    if (reqId && /^[A-Za-z0-9._-]{1,128}$/.test(reqId)) {
      reqHeaders['X-Request-Id'] = reqId;
    }
    const forwardedFor = request.headers.get('x-forwarded-for') || request.headers.get('x-real-ip');
    if (forwardedFor && /^[0-9a-fA-F:.,\s]{1,128}$/.test(forwardedFor)) {
      reqHeaders['X-Forwarded-For'] = forwardedFor.trim();
    }
    const response = await fetch(new URL('/query', backend), {
      method: 'POST', headers: reqHeaders,
      body: JSON.stringify({ query: payload.query.trim() }), cache: 'no-store',
      signal: AbortSignal.timeout(65_000),
    });
    if (!response.ok) return NextResponse.json({ error: 'Service unavailable' }, { status: 503 });
    return NextResponse.json(await response.json(), { headers: { 'Cache-Control': 'no-store' } });
  } catch { return NextResponse.json({ error: 'Service unavailable' }, { status: 503 }); }
}
