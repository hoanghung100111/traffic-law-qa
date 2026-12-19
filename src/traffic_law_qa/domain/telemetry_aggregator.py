"""Pure domain SRE multi-window telemetry collector plus Prometheus exporter."""

import time
from collections import deque
from dataclasses import dataclass
from threading import Lock
from typing import Literal, Protocol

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
    ttft_p50_ms: float = 0.0
    ttft_p95_ms: float = 0.0
    avg_tpot_ms: float = 0.0


@dataclass(frozen=True)
class TelemetrySnapshot:
    """Dual-window snapshot feeding Google SRE multi-burn-rate evaluation."""

    total_requests: int
    total_errors: int
    total_rate_limited: int
    query_class_counts: dict[str, int]
    long_window: WindowMetrics
    short_window: WindowMetrics
    active_streams: int = 0
    stream_cancellations: int = 0
    stream_errors: int = 0
    admission_rejected: int = 0
    singleflight_coalesced: int = 0
    ungrounded_claims: int = 0
    feedback_positive: int = 0
    feedback_negative: int = 0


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
        self._rag_events: deque[tuple[float, QueryClass, bool, int, float, float, float, float]] = (
            deque()
        )
        self._total_requests = 0
        self._total_errors = 0
        self._total_rate_limited = 0
        self._active_streams = 0
        self._stream_cancellations = 0
        self._stream_errors = 0
        self._admission_rejected = 0
        self._singleflight_coalesced = 0
        self._ungrounded_claims = 0
        self._feedback_positive = 0
        self._feedback_negative = 0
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
                    timings.ttft_ms,
                    timings.tpot_ms,
                )
            )
            self._prune_locked(ts)

    def record_stream_event(self, event: Literal["open", "close", "cancel", "error"]) -> None:
        """Track live SSE stream concurrency, client cancellations, mid-stream errors."""
        with self._lock:
            if event == "open":
                self._active_streams += 1
            elif event == "close":
                self._active_streams = max(0, self._active_streams - 1)
            elif event == "cancel":
                self._stream_cancellations += 1
            elif event == "error":
                self._stream_errors += 1

    def record_admission_rejection(self) -> None:
        """Increment bounded queue overload rejection counter."""
        with self._lock:
            self._admission_rejected += 1

    def record_singleflight_coalesced(self) -> None:
        """Increment duplicate concurrent query coalescing counter."""
        with self._lock:
            self._singleflight_coalesced += 1

    def record_verification_outcome(self, *, verified: bool) -> None:
        """Record legal citation or numerical verification mismatches."""
        if not verified:
            with self._lock:
                self._ungrounded_claims += 1

    def record_feedback(self, *, rating: Literal["up", "down"]) -> None:
        """Record user thumbs-up or thumbs-down quality feedback."""
        with self._lock:
            if rating == "up":
                self._feedback_positive += 1
            else:
                self._feedback_negative += 1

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
                active_streams=self._active_streams,
                stream_cancellations=self._stream_cancellations,
                stream_errors=self._stream_errors,
                admission_rejected=self._admission_rejected,
                singleflight_coalesced=self._singleflight_coalesced,
                ungrounded_claims=self._ungrounded_claims,
                feedback_positive=self._feedback_positive,
                feedback_negative=self._feedback_negative,
            )

    def render_prometheus(self, slo: SloTargetsLike, now: float | None = None) -> str:
        """Render Prometheus text exposition format metrics without high-cardinality labels."""
        snap = self.snapshot(latency_threshold_ms=slo.latency_threshold_ms, now=now)
        lw = snap.long_window
        sw = snap.short_window
        allowed_err = max(1e-6, 1.0 - slo.availability_target)
        avail_burn_long = ((lw.server_errors / lw.requests) / allowed_err) if lw.requests else 0.0
        avail_burn_short = ((sw.server_errors / sw.requests) / allowed_err) if sw.requests else 0.0
        zero_cit_ratio = (
            (lw.zero_citation_legal_queries / lw.legal_queries) if lw.legal_queries else 0.0
        )
        total_rag = sum(snap.query_class_counts.values())
        cache_ratio = (lw.cache_hits / max(1, lw.legal_queries)) if total_rag else 0.0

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
            "# HELP traffic_law_qa_ttft_ms Rolling Time-To-First-Token quantiles.",
            "# TYPE traffic_law_qa_ttft_ms gauge",
            f'traffic_law_qa_ttft_ms{{quantile="0.5"}} {lw.ttft_p50_ms:.3f}',
            f'traffic_law_qa_ttft_ms{{quantile="0.95"}} {lw.ttft_p95_ms:.3f}',
            "# HELP traffic_law_qa_tpot_ms_avg Rolling average Time-Per-Output-Token.",
            "# TYPE traffic_law_qa_tpot_ms_avg gauge",
            f"traffic_law_qa_tpot_ms_avg {lw.avg_tpot_ms:.3f}",
            "# HELP traffic_law_qa_active_streams Active concurrent SSE streams.",
            "# TYPE traffic_law_qa_active_streams gauge",
            f"traffic_law_qa_active_streams {snap.active_streams}",
            "# HELP traffic_law_qa_stream_cancellations_total Client stream disconnects.",
            "# TYPE traffic_law_qa_stream_cancellations_total counter",
            f"traffic_law_qa_stream_cancellations_total {snap.stream_cancellations}",
            "# HELP traffic_law_qa_admission_rejected_total Overload admission rejections.",
            "# TYPE traffic_law_qa_admission_rejected_total counter",
            f"traffic_law_qa_admission_rejected_total {snap.admission_rejected}",
            "# HELP traffic_law_qa_singleflight_coalesced_total Coalesced duplicate queries.",
            "# TYPE traffic_law_qa_singleflight_coalesced_total counter",
            f"traffic_law_qa_singleflight_coalesced_total {snap.singleflight_coalesced}",
            "# HELP traffic_law_qa_ungrounded_claims_total Post-generation ungrounded claims.",
            "# TYPE traffic_law_qa_ungrounded_claims_total counter",
            f"traffic_law_qa_ungrounded_claims_total {snap.ungrounded_claims}",
            "# HELP traffic_law_qa_feedback_total User answer quality feedback counts.",
            "# TYPE traffic_law_qa_feedback_total counter",
            f'traffic_law_qa_feedback_total{{rating="up"}} {snap.feedback_positive}',
            f'traffic_law_qa_feedback_total{{rating="down"}} {snap.feedback_negative}',
            "# HELP traffic_law_qa_cache_hit_ratio Rolling answer cache hit ratio.",
            "# TYPE traffic_law_qa_cache_hit_ratio gauge",
            f"traffic_law_qa_cache_hit_ratio {min(1.0, cache_ratio):.4f}",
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
        ttft_vals = [ev[6] for ev in legal if ev[6] > 0.0]
        tpot_vals = [ev[7] for ev in legal if ev[7] > 0.0]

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
            ttft_p50_ms=EvaluationScorer.percentile(ttft_vals, 0.50) or 0.0,
            ttft_p95_ms=EvaluationScorer.percentile(ttft_vals, 0.95) or 0.0,
            avg_tpot_ms=round(sum(tpot_vals) / len(tpot_vals), 3) if tpot_vals else 0.0,
        )
