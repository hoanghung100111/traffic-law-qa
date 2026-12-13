/**
 * Open-Loop Arrival-Rate k6 Load & Capacity Test for Traffic Law QA
 * Avoids Coordinated Omission via `ramping-arrival-rate` executor.
 *
 * Usage (Local / Staging ONLY — never point at unapproved production!):
 *   BASE_URL=http://127.0.0.1:8000 MAX_RATE_RPS=50 k6 run infra/loadtest/k6_streaming_load.js
 */
import http from 'k6/http';
import { check } from 'k6';
import { Counter, Trend } from 'k6/metrics';

const BASE_URL = __ENV.BASE_URL || 'http://127.0.0.1:8000';
const MAX_RATE = Number(__ENV.MAX_RATE_RPS || 50);

const e2eLatency = new Trend('rag_e2e_latency_ms', true);
const streamTtfb = new Trend('rag_stream_ttfb_ms', true);
const sloGoodput = new Counter('rag_slo_goodput_total');
const overloadRejected = new Counter('rag_overload_503_total');

const WORKLOAD_MIX = [
  { tier: 'cache_hot', stream: false, query: 'vượt đèn đỏ xe máy bị phạt bao nhiêu' },
  { tier: 'easy', stream: false, query: 'không đội mũ bảo hiểm xe máy phạt bao nhiêu' },
  { tier: 'diacriticless', stream: false, query: 'xe o to dung dien thoai phat bao nhieu' },
  { tier: 'out_of_scope', stream: false, query: 'thời tiết Hà Nội hôm nay thế nào' },
  { tier: 'medium_stream', stream: true, query: 'so sánh mức phạt vượt đèn đỏ giữa xe máy và xe ô tô' },
  {
    tier: 'hard_stream',
    stream: true,
    query: 'người lái xe máy vừa vượt đèn đỏ vừa không đội mũ bảo hiểm bị phạt thế nào',
  },
];

export const options = {
  scenarios: {
    open_loop_arrival_ramp: {
      executor: 'ramping-arrival-rate',
      startRate: 2,
      timeUnit: '1s',
      preAllocatedVUs: 20,
      maxVUs: Math.max(100, MAX_RATE * 6),
      stages: [
        { target: Math.min(10, MAX_RATE), duration: '30s' },
        { target: Math.min(25, MAX_RATE), duration: '45s' },
        { target: MAX_RATE, duration: '60s' },
        { target: 0, duration: '15s' },
      ],
    },
  },
  thresholds: {
    // Hard safety & stop conditions protecting SLO and cloud budget
    http_req_failed: [{ threshold: 'rate<0.05', abortOnFail: true, delayAbortEval: '15s' }],
    rag_e2e_latency_ms: ['p(95)<2500', 'p(99)<4500'],
    rag_stream_ttfb_ms: ['p(95)<800'],
  },
};

export default function () {
  const sample = WORKLOAD_MIX[Math.floor(Math.random() * WORKLOAD_MIX.length)];
  const endpoint = sample.stream ? `${BASE_URL}/query/stream` : `${BASE_URL}/query`;
  const headers = {
    'Content-Type': 'application/json',
    Accept: sample.stream ? 'text/event-stream' : 'application/json',
  };

  const res = http.post(endpoint, JSON.stringify({ query: sample.query }), {
    headers,
    timeout: '30s',
    tags: { tier: sample.tier, stream: String(sample.stream) },
  });

  if (res.status === 503) {
    overloadRejected.add(1);
    return;
  }

  const ok = check(res, {
    'status is 200 or controlled 429': r => r.status === 200 || r.status === 429,
  });

  if (res.status === 200) {
    e2eLatency.add(res.timings.duration);
    if (sample.stream) {
      streamTtfb.add(res.timings.waiting);
    }
    if (ok && res.timings.duration <= 2500) {
      sloGoodput.add(1);
    }
  }
}
