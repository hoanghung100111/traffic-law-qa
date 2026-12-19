import { NextResponse } from 'next/server';
import { readLimitedBody } from '../query/read-limited-body.js';

const ALLOWED_RATINGS = new Set(['up', 'down']);
const ALLOWED_REASONS = new Set(['wrong_fine', 'wrong_citation', 'outdated', 'incomplete', 'other']);

export async function POST(request) {
  const origin = request.headers.get('origin');
  if (origin && origin !== request.nextUrl.origin) {
    return NextResponse.json({ error: 'Forbidden' }, { status: 403 });
  }
  const contentType = request.headers.get('content-type')?.split(';', 1)[0].trim().toLowerCase();
  if (contentType !== 'application/json') {
    return NextResponse.json({ error: 'Unsupported content type' }, { status: 415 });
  }
  let payload;
  try {
    payload = await readLimitedBody(request);
  } catch (error) {
    return NextResponse.json(
      { error: 'Invalid request' },
      { status: error instanceof RangeError ? 413 : 400 }
    );
  }
  const allowedKeys = new Set(['rating', 'reason', 'query_preview']);
  if (
    !payload ||
    !ALLOWED_RATINGS.has(payload.rating) ||
    Object.keys(payload).some(k => !allowedKeys.has(k)) ||
    (payload.reason != null && !ALLOWED_REASONS.has(payload.reason)) ||
    (payload.query_preview != null &&
      (typeof payload.query_preview !== 'string' || payload.query_preview.length > 200))
  ) {
    return NextResponse.json({ error: 'Invalid feedback payload' }, { status: 400 });
  }
  const backend = process.env.BACKEND_URL;
  if (!backend) {
    return NextResponse.json({ status: 'recorded', rating: payload.rating }, { status: 202 });
  }
  try {
    const headers = { 'Content-Type': 'application/json' };
    const reqId = request.headers.get('x-request-id');
    if (reqId && /^[A-Za-z0-9._-]{1,128}$/.test(reqId)) {
      headers['X-Request-Id'] = reqId;
    }
    const forwardedFor = request.headers.get('x-forwarded-for') || request.headers.get('x-real-ip');
    if (forwardedFor && /^[0-9a-fA-F:.,\s]{1,128}$/.test(forwardedFor)) {
      headers['X-Forwarded-For'] = forwardedFor.trim();
    }
    const response = await fetch(new URL('/feedback', backend), {
      method: 'POST',
      headers,
      body: JSON.stringify({
        rating: payload.rating,
        reason: payload.reason ?? null,
        query_preview: (payload.query_preview || '').slice(0, 200),
      }),
      cache: 'no-store',
      signal: AbortSignal.timeout(10_000),
    });
    if (!response.ok) {
      return NextResponse.json({ error: 'Feedback rejected' }, { status: response.status });
    }
    return NextResponse.json(await response.json(), {
      status: 202,
      headers: { 'Cache-Control': 'no-store' },
    });
  } catch {
    return NextResponse.json({ error: 'Service unavailable' }, { status: 503 });
  }
}
