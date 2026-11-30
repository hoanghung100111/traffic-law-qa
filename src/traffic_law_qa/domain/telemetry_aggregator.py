"""Pure domain SRE multi-window telemetry collector plus Prometheus exporter."""

import time
from collections import deque
from dataclasses import dataclass
from threading import Lock
from typing import Protocol

from traffic_law_qa.domain.evaluation_scorer import EvaluationScorer
from traffic_law_qa.domain.value_objects import QueryClass, StageTimings


class SloTargetsLike(Protocol):
    """Minimal SLO target protocol used when computing Prometheus burn rates."""

    @property
    def availability_target(self) -> float: ...

    @property
    def latency_target(self) -> float: ...

    @property
    def latency_threshold_ms(self) -> float: ...


@dataclass(frozen=True)
class WindowMetrics:
    """Aggregated RED plus RAG telemetry within one observation window."""

    requests: int
    server_errors: int
    rate_limited: int
    slow_requests_over_threshold: int
    legal_queries: int
    zero_citation_legal_queries: int
    cache_hits: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    avg_retrieve_ms: float
    avg_generate_ms: float


@dataclass(frozen=True)
class TelemetrySnapshot:
    """Dual-window snapshot feeding Google SRE multi-burn-rate evaluation."""

    total_requests: int
    total_errors: int
    total_rate_limited: int
    query_class_counts: dict[str, int]
    long_window: WindowMetrics
    short_window: WindowMetrics


class TelemetryAggregator:
    """Collects redacted runtime events across Google SRE 1:12 long/short windows."""

    def __init__(
        self,
        long_window_seconds: int = 3600,
        short_window_seconds: int = 300,
        latency_threshold_ms: float = 2500.0,
        max_events: int = 20000,
    ) -> None:
        self._long_sec = long_window_seconds
        self._short_sec = short_window_seconds
        self._lat_threshold = latency_threshold_ms
        self._max_events = max_events
        self._lock = Lock()
        self._http_events: deque[tuple[float, int, float]] = deque()
        self._rag_events: deque[tuple[float, QueryClass, bool, int, float, float]] = deque()
        self._total_requests = 0
        self._total_errors = 0
        self._total_rate_limited = 0
        self._class_counts: dict[str, int] = {
            str(QueryClass.SIMPLE_LEGAL): 0,
            str(QueryClass.COMPLEX_LEGAL): 0,
            str(QueryClass.OUT_OF_SCOPE): 0,
        }

    def record_http_request(
        self,
        status_code: int,
        duration_ms: float,
        now: float | None = None,
    ) -> None:
        """Record redacted HTTP completion event."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            self._total_requests += 1
            if status_code >= 500:
                self._total_errors += 1
            if status_code == 429:
                self._total_rate_limited += 1
            self._http_events.append((ts, status_code, duration_ms))
            self._prune_locked(ts)

    def record_rag_outcome(
        self,
        query_class: QueryClass,
        cache_hit: bool,
        citation_count: int,
        timings: StageTimings,
        now: float | None = None,
    ) -> None:
        """Record redacted RAG routing, grounding, per-stage timing outcome."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            key = str(query_class)
            self._class_counts[key] = self._class_counts.get(key, 0) + 1
            self._rag_events.append(
                (
                    ts,
                    query_class,
                    cache_hit,
                    citation_count,
                    timings.retrieve_ms,
                    timings.generate_ms,
                )
            )
            self._prune_locked(ts)

    def snapshot(
        self,
        latency_threshold_ms: float | None = None,
        now: float | None = None,
    ) -> TelemetrySnapshot:
        """Produce thread-safe dual-window TelemetrySnapshot."""
        ts = time.monotonic() if now is None else now
        threshold = self._lat_threshold if latency_threshold_ms is None else latency_threshold_ms
        with self._lock:
            self._prune_locked(ts)
            long_m = self._summarize_window(ts - self._long_sec, threshold)
            short_m = self._summarize_window(ts - self._short_sec, threshold)
            return TelemetrySnapshot(
                total_requests=self._total_requests,
                total_errors=self._total_errors,
                total_rate_limited=self._total_rate_limited,
                query_class_counts=dict(self._class_counts),
                long_window=long_m,
                short_window=short_m,
            )

    def render_prometheus(self, slo: SloTargetsLike, now: float | None = None) -> str:
        """Render Prometheus text exposition format metrics without external libraries."""
        snap = self.snapshot(latency_threshold_ms=slo.latency_threshold_ms, now=now)
        lw = snap.long_window
        sw = snap.short_window
        allowed_err = max(1e-6, 1.0 - slo.availability_target)
        avail_burn_long = ((lw.server_errors / lw.requests) / allowed_err) if lw.requests else 0.0
        avail_burn_short = ((sw.server_errors / sw.requests) / allowed_err) if sw.requests else 0.0
        zero_cit_ratio = (
            (lw.zero_citation_legal_queries / lw.legal_queries) if lw.legal_queries else 0.0
        )

        lines = [
            "# HELP traffic_law_qa_http_requests_total Total HTTP requests processed.",
            "# TYPE traffic_law_qa_http_requests_total counter",
            f"traffic_law_qa_http_requests_total {snap.total_requests}",
            "# HELP traffic_law_qa_http_errors_total Total HTTP 5xx errors.",
            "# TYPE traffic_law_qa_http_errors_total counter",
            f"traffic_law_qa_http_errors_total {snap.total_errors}",
            "# HELP traffic_law_qa_rate_limited_total Total HTTP 429 rate-limited requests.",
            "# TYPE traffic_law_qa_rate_limited_total counter",
            f"traffic_law_qa_rate_limited_total {snap.total_rate_limited}",
            "# HELP traffic_law_qa_availability_burn_rate Google SRE error budget burn rate.",
            "# TYPE traffic_law_qa_availability_burn_rate gauge",
            f'traffic_law_qa_availability_burn_rate{{window="long"}} {avail_burn_long:.4f}',
            f'traffic_law_qa_availability_burn_rate{{window="short"}} {avail_burn_short:.4f}',
            "# HELP traffic_law_qa_latency_ms Rolling long-window HTTP latency quantiles.",
            "# TYPE traffic_law_qa_latency_ms gauge",
            f'traffic_law_qa_latency_ms{{quantile="0.5"}} {lw.p50_ms:.3f}',
            f'traffic_law_qa_latency_ms{{quantile="0.95"}} {lw.p95_ms:.3f}',
            f'traffic_law_qa_latency_ms{{quantile="0.99"}} {lw.p99_ms:.3f}',
            "# HELP traffic_law_qa_rag_zero_citation_ratio Legal queries lacking citations.",
            "# TYPE traffic_law_qa_rag_zero_citation_ratio gauge",
            f"traffic_law_qa_rag_zero_citation_ratio {zero_cit_ratio:.4f}",
        ]
        return "\n".join(lines) + "\n"

    def _prune_locked(self, now: float) -> None:
        cutoff = now - self._long_sec
        while self._http_events and (
            self._http_events[0][0] < cutoff or len(self._http_events) > self._max_events
        ):
            self._http_events.popleft()
        while self._rag_events and (
            self._rag_events[0][0] < cutoff or len(self._rag_events) > self._max_events
        ):
            self._rag_events.popleft()

    def _summarize_window(self, cutoff: float, threshold_ms: float) -> WindowMetrics:
        http_slice = [ev for ev in self._http_events if ev[0] >= cutoff]
        rag_slice = [ev for ev in self._rag_events if ev[0] >= cutoff]

        durations = [ev[2] for ev in http_slice]
        errors = sum(1 for ev in http_slice if ev[1] >= 500)
        limited = sum(1 for ev in http_slice if ev[1] == 429)
        slow = sum(1 for d in durations if d > threshold_ms)

        legal = [ev for ev in rag_slice if ev[1] != QueryClass.OUT_OF_SCOPE]
        zero_cit = sum(1 for ev in legal if ev[3] == 0)
        cache_hits = sum(1 for ev in rag_slice if ev[2])
        ret_vals = [ev[4] for ev in legal if ev[4] > 0.0]
        gen_vals = [ev[5] for ev in legal if ev[5] > 0.0]

        return WindowMetrics(
            requests=len(http_slice),
            server_errors=errors,
            rate_limited=limited,
            slow_requests_over_threshold=slow,
            legal_queries=len(legal),
            zero_citation_legal_queries=zero_cit,
            cache_hits=cache_hits,
            p50_ms=EvaluationScorer.percentile(durations, 0.50) or 0.0,
            p95_ms=EvaluationScorer.percentile(durations, 0.95) or 0.0,
            p99_ms=EvaluationScorer.percentile(durations, 0.99) or 0.0,
            avg_retrieve_ms=round(sum(ret_vals) / len(ret_vals), 3) if ret_vals else 0.0,
            avg_generate_ms=round(sum(gen_vals) / len(gen_vals), 3) if gen_vals else 0.0,
        )
