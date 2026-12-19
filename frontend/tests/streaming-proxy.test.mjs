import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import http from 'node:http';
import { after, before, test } from 'node:test';
import { setTimeout as delay } from 'node:timers/promises';
import { consumeSsePostStream } from '../app/sse-client.js';

let backend;
let app;
let base;
let lastHeaders = {};

before(async () => {
  backend = http.createServer(async (request, response) => {
    lastHeaders = request.headers;
    if (request.url === '/query/stream' && request.method === 'POST') {
      response.writeHead(200, {
        'Content-Type': 'text/event-stream; charset=utf-8',
        'Cache-Control': 'no-cache, no-store, no-transform',
        Connection: 'keep-alive',
      });
      response.write(
        'event: metadata\ndata: {"v":1,"event":"metadata","query_class":"complex_legal","citations":["Điều 7 Khoản 7 — 168/2024/NĐ-CP"]}\n\n'
      );
      // Split multi-byte Vietnamese UTF-8 ("Phạt 4.000.000 đồng") mid-byte across delayed TCP chunks!
      const rawBytes = Buffer.from(
        'event: delta\ndata: {"v":1,"event":"delta","content":"Phạt 4.000.000 đồng"}\n\n',
        'utf8'
      );
      const splitIndex = rawBytes.indexOf(Buffer.from('đồng', 'utf8')) + 1;
      response.write(rawBytes.subarray(0, splitIndex));
      await delay(180);
      response.write(rawBytes.subarray(splitIndex));
      await delay(180);
      response.end(
        'event: done\ndata: {"v":1,"event":"done","latency_ms":365,"verification_status":"verified"}\n\n'
      );
      return;
    }
    response.writeHead(200, { 'content-type': 'application/json' });
    response.end(JSON.stringify({ ok: true, idempotencyKey: request.headers['idempotency-key'] || null }));
  });

  await new Promise(resolve => backend.listen(0, '127.0.0.1', resolve));
  const probe = http.createServer();
  await new Promise(resolve => probe.listen(0, '127.0.0.1', resolve));
  const port = probe.address().port;
  await new Promise(resolve => probe.close(resolve));
  base = `http://127.0.0.1:${port}`;

  app = spawn(
    process.execPath,
    ['node_modules/next/dist/bin/next', 'start', '--hostname', '127.0.0.1', '--port', String(port)],
    {
      env: {
        ...process.env,
        BACKEND_URL: `http://127.0.0.1:${backend.address().port}`,
        NEXT_TELEMETRY_DISABLED: '1',
      },
      stdio: 'ignore',
    }
  );
  for (let attempt = 0; attempt < 100; attempt++) {
    if (app.exitCode !== null) throw new Error('Next.js exited before becoming ready');
    try {
      if ((await fetch(base)).ok) return;
    } catch {}
    await delay(100);
  }
  throw new Error('Next.js did not become ready');
});

after(async () => {
  if (app && app.exitCode === null) app.kill();
  if (backend) await new Promise(resolve => backend.close(resolve));
});

test('BFF /api/query/stream forwards incremental SSE without full buffering and preserves split Vietnamese UTF-8', async () => {
  const started = performance.now();
  let metadataArrivalMs = null;
  let deltaText = '';
  let doneStatus = null;

  await consumeSsePostStream(
    `${base}/api/query/stream`,
    { query: 'vượt đèn đỏ xe máy bị phạt bao nhiêu' },
    {
      onEvent(type, payload) {
        if (type === 'metadata' && metadataArrivalMs === null) {
          metadataArrivalMs = performance.now() - started;
        } else if (type === 'delta') {
          deltaText += payload.content;
        } else if (type === 'done') {
          doneStatus = payload.verification_status;
        }
      },
    }
  );

  const totalMs = performance.now() - started;
  assert.ok(metadataArrivalMs !== null && metadataArrivalMs < totalMs - 200);
  assert.equal(deltaText, 'Phạt 4.000.000 đồng');
  assert.equal(doneStatus, 'verified');
});

test('BFF /api/query/stream forwards sanitized X-Forwarded-For client IP', async () => {
  const resp = await fetch(`${base}/api/query/stream`, {
    method: 'POST',
    headers: {
      'content-type': 'application/json',
      'x-forwarded-for': '203.0.113.42',
    },
    body: JSON.stringify({ query: 'xe máy vượt đèn đỏ' }),
  });
  assert.equal(resp.status, 200);
  await resp.text();
  assert.equal(lastHeaders['x-forwarded-for'], '203.0.113.42');
});

test('chat proxy forwards valid Idempotency-Key header to backend', async () => {
  const sid = '0123456789abcdef0123456789abcdef';
  const resp = await fetch(`${base}/api/chat/sessions/${sid}/messages`, {
    method: 'POST',
    headers: {
      authorization: 'Bearer example',
      'content-type': 'application/json',
      'idempotency-key': 'idem_retry_001',
    },
    body: JSON.stringify({ query: 'xe máy vượt đèn đỏ' }),
  });
  assert.equal(resp.status, 200);
  assert.equal(lastHeaders['idempotency-key'], 'idem_retry_001');
});
