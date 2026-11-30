import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import http from 'node:http';
import { after, before, test } from 'node:test';
import { setTimeout as delay } from 'node:timers/promises';

let backend;
let app;
let base;

before(async () => {
  backend = http.createServer((request, response) => {
    response.writeHead(200, { 'content-type': 'application/json' });
    response.end(JSON.stringify({ url: request.url, authenticated: request.headers.authorization === 'Bearer example' }));
  });
  await new Promise(resolve => backend.listen(0, '127.0.0.1', resolve));
  const probe = http.createServer();
  await new Promise(resolve => probe.listen(0, '127.0.0.1', resolve));
  const port = probe.address().port;
  await new Promise(resolve => probe.close(resolve));
  base = `http://127.0.0.1:${port}`;
  app = spawn(process.execPath, ['node_modules/next/dist/bin/next', 'start', '--hostname', '127.0.0.1', '--port', String(port)], {
    env: { ...process.env, BACKEND_URL: `http://127.0.0.1:${backend.address().port}`, NEXT_TELEMETRY_DISABLED: '1' },
    stdio: 'ignore',
  });
  for (let attempt = 0; attempt < 100; attempt++) {
    if (app.exitCode !== null) throw new Error('Next.js exited before becoming ready');
    try { if ((await fetch(base)).ok) return; } catch {}
    await delay(100);
  }
  throw new Error('Next.js did not become ready');
});

after(async () => {
  if (app && app.exitCode === null) app.kill();
  if (backend) await new Promise(resolve => backend.close(resolve));
});

test('pagination cursor is forwarded only to the fixed backend route', async () => {
  const response = await fetch(`${base}/api/chat/sessions/page?cursor=abc_123&limit=2`, { headers: { authorization: 'Bearer example' } });
  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), { url: '/chat/sessions/page?cursor=abc_123&limit=2', authenticated: true });
});

test('private routes reject missing auth, invalid paths and extra query parameters', async () => {
  assert.equal((await fetch(`${base}/api/chat/sessions/page`)).status, 401);
  assert.equal((await fetch(`${base}/api/chat/sessions/invalid/messages/page`, { headers: { authorization: 'Bearer example' } })).status, 404);
  assert.equal((await fetch(`${base}/api/chat/sessions/page?user_id=other`, { headers: { authorization: 'Bearer example' } })).status, 400);
  assert.equal((await fetch(`${base}/api/chat/sessions/page`, { headers: { authorization: 'Bearer example', origin: 'https://other.invalid' } })).status, 403);
});
