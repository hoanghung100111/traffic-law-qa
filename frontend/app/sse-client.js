/**
 * UTF-8 multi-byte-safe & frame-boundary-safe SSE reader over POST ReadableStream.
 * Preserves Vietnamese diacritics across arbitrary TCP packet boundaries.
 */
export async function consumeSsePostStream(url, payload, { signal, onEvent }) {
  const response = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
    body: JSON.stringify(payload),
    cache: 'no-store',
    signal,
  });

  if (!response.ok || !response.body) {
    const err = new Error(response.status === 429 ? 'rate_limited' : 'unavailable');
    err.status = response.status;
    throw err;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        buffer += decoder.decode();
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      buffer = drainFrames(buffer, onEvent);
    }
    if (buffer.trim()) {
      drainFrames(`${buffer}\n\n`, onEvent);
    }
  } finally {
    try {
      reader.releaseLock();
    } catch {}
  }
}

function drainFrames(buffer, onEvent) {
  let normalized = buffer.replace(/\r\n/g, '\n');
  let boundary = normalized.indexOf('\n\n');
  while (boundary !== -1) {
    const rawFrame = normalized.slice(0, boundary);
    normalized = normalized.slice(boundary + 2);
    parseSingleFrame(rawFrame, onEvent);
    boundary = normalized.indexOf('\n\n');
  }
  return normalized;
}

function parseSingleFrame(rawFrame, onEvent) {
  if (!rawFrame || rawFrame.startsWith(':')) return;
  let eventName = 'message';
  const dataLines = [];
  for (const line of rawFrame.split('\n')) {
    if (!line || line.startsWith(':')) continue;
    if (line.startsWith('event:')) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith('data:')) {
      dataLines.push(line.slice(5).trimStart());
    }
  }
  if (dataLines.length === 0) return;
  try {
    const parsed = JSON.parse(dataLines.join('\n'));
    onEvent(parsed.event || eventName, parsed);
  } catch {
    // Ignore malformed frame safely
  }
}
