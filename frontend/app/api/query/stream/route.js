import { NextResponse } from 'next/server';

export const dynamic = 'force-dynamic';

const MAX_BODY_BYTES = 16_384;
const MAX_QUERY_LENGTH = 2_000;

async function readLimitedBody(request) {
  if (!request.body) return null;
  const reader = request.body.getReader();
  const decoder = new TextDecoder();
  let size = 0;
  let body = '';
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    size += value.byteLength;
    if (size > MAX_BODY_BYTES) {
      await reader.cancel();
      throw new RangeError('too large');
    }
    body += decoder.decode(value, { stream: true });
  }
  return JSON.parse(body + decoder.decode());
}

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
  if (
    !payload ||
    typeof payload.query !== 'string' ||
    !payload.query.trim() ||
    payload.query.length > MAX_QUERY_LENGTH ||
    Object.keys(payload).some(key => key !== 'query')
  ) {
    return NextResponse.json({ error: 'Invalid query' }, { status: 400 });
  }
  const backend = process.env.BACKEND_URL;
  if (!backend) {
    return NextResponse.json({ error: 'Service unavailable' }, { status: 503 });
  }

  const abortController = new AbortController();
  const timeoutId = setTimeout(() => abortController.abort(), 75_000);
  const onClientAbort = () => abortController.abort();
  request.signal?.addEventListener('abort', onClientAbort, { once: true });

  try {
    const reqHeaders = {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
    };
    const reqId = request.headers.get('x-request-id');
    if (reqId && /^[A-Za-z0-9._-]{1,128}$/.test(reqId)) {
      reqHeaders['X-Request-Id'] = reqId;
    }

    const upstream = await fetch(new URL('/query/stream', backend), {
      method: 'POST',
      headers: reqHeaders,
      body: JSON.stringify({ query: payload.query.trim() }),
      cache: 'no-store',
      signal: abortController.signal,
    });

    if (!upstream.ok || !upstream.body) {
      clearTimeout(timeoutId);
      request.signal?.removeEventListener('abort', onClientAbort);
      const status = upstream.status === 429 || upstream.status === 400 ? upstream.status : 503;
      const headers = { 'Cache-Control': 'no-store' };
      const retryAfter = upstream.headers.get('retry-after');
      if (retryAfter) headers['Retry-After'] = retryAfter;
      return NextResponse.json({ error: 'Service unavailable' }, { status, headers });
    }

    const upstreamReader = upstream.body.getReader();
    const proxyStream = new ReadableStream({
      async pull(controller) {
        try {
          const { done, value } = await upstreamReader.read();
          if (done) {
            clearTimeout(timeoutId);
            request.signal?.removeEventListener('abort', onClientAbort);
            controller.close();
            return;
          }
          controller.enqueue(value);
        } catch (err) {
          clearTimeout(timeoutId);
          request.signal?.removeEventListener('abort', onClientAbort);
          controller.error(err);
        }
      },
      async cancel() {
        clearTimeout(timeoutId);
        request.signal?.removeEventListener('abort', onClientAbort);
        abortController.abort();
        try {
          await upstreamReader.cancel();
        } catch {}
      },
    });

    return new Response(proxyStream, {
      status: 200,
      headers: {
        'Content-Type': 'text/event-stream; charset=utf-8',
        'Cache-Control': 'no-cache, no-store, no-transform',
        Connection: 'keep-alive',
        'X-Accel-Buffering': 'no',
        'Content-Encoding': 'identity',
      },
    });
  } catch {
    clearTimeout(timeoutId);
    request.signal?.removeEventListener('abort', onClientAbort);
    return NextResponse.json({ error: 'Service unavailable' }, { status: 503 });
  }
}
