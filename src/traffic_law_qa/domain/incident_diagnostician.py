"""Pure domain RCACopilot-inspired AIOps root-cause analyzer with SRE burn rates."""

from dataclasses import dataclass

from traffic_law_qa.domain.telemetry_aggregator import TelemetrySnapshot, WindowMetrics


@dataclass(frozen=True)
class SloPolicy:
    """Google SRE multi-window multi-burn-rate alerting policy."""

    availability_target: float = 0.99
    latency_target: float = 0.95
    latency_threshold_ms: float = 2500.0
    long_window_seconds: int = 3600
    short_window_seconds: int = 300
    page_burn_rate: float = 14.4
    ticket_burn_rate: float = 3.0
    max_zero_citation_drift_ratio: float = 0.25
    max_rate_limited_ratio: float = 0.20
    minimum_requests_for_alert: int = 5


@dataclass(frozen=True)
class IncidentDiagnosis:
    """Redacted AIOps incident triage report with fault localization plus runbook."""

    severity: str
    root_cause_category: str
    summary: str
    availability_burn_rate_long: float
    availability_burn_rate_short: float
    latency_burn_rate_long: float
    latency_burn_rate_short: float
    zero_citation_ratio: float
    rate_limited_ratio: float
    runbook_actions: tuple[str, ...]


class IncidentDiagnostician:
    """Maps Google SRE multi-window burn-rate breaches onto deterministic RCA playbooks."""

    def __init__(self, policy: SloPolicy) -> None:
        self._policy = policy

    def diagnose(self, snapshot: TelemetrySnapshot) -> IncidentDiagnosis:
        """Evaluate dual-window burn rates localizing the dominant fault domain."""
        lw = snapshot.long_window
        sw = snapshot.short_window

        avail_long = self._burn_rate(
            lw.server_errors, lw.requests, 1.0 - self._policy.availability_target
        )
        avail_short = self._burn_rate(
            sw.server_errors, sw.requests, 1.0 - self._policy.availability_target
        )
        lat_long = self._burn_rate(
            lw.slow_requests_over_threshold, lw.requests, 1.0 - self._policy.latency_target
        )
        lat_short = self._burn_rate(
            sw.slow_requests_over_threshold, sw.requests, 1.0 - self._policy.latency_target
        )
        zero_cit_ratio = (
            (lw.zero_citation_legal_queries / lw.legal_queries) if lw.legal_queries else 0.0
        )
        limited_ratio = (lw.rate_limited / lw.requests) if lw.requests else 0.0

        if sw.requests < self._policy.minimum_requests_for_alert:
            return IncidentDiagnosis(
                severity="HEALTHY",
                root_cause_category="NONE",
                summary="Traffic volume below alert floor; observed signals nominal.",
                availability_burn_rate_long=avail_long,
                availability_burn_rate_short=avail_short,
                latency_burn_rate_long=lat_long,
                latency_burn_rate_short=lat_short,
                zero_citation_ratio=round(zero_cit_ratio, 4),
                rate_limited_ratio=round(limited_ratio, 4),
                runbook_actions=(),
            )

        avail_severity = self._window_severity(avail_long, avail_short)
        lat_severity = self._window_severity(lat_long, lat_short)
        severity = self._max_severity(avail_severity, lat_severity)

        if severity != "HEALTHY":
            category, summary, actions = self._localize_slo_fault(lw, sw, avail_severity)
            return IncidentDiagnosis(
                severity=severity,
                root_cause_category=category,
                summary=summary,
                availability_burn_rate_long=avail_long,
                availability_burn_rate_short=avail_short,
                latency_burn_rate_long=lat_long,
                latency_burn_rate_short=lat_short,
                zero_citation_ratio=round(zero_cit_ratio, 4),
                rate_limited_ratio=round(limited_ratio, 4),
                runbook_actions=actions,
            )

        if lw.legal_queries >= self._policy.minimum_requests_for_alert and (
            zero_cit_ratio > self._policy.max_zero_citation_drift_ratio
        ):
            return IncidentDiagnosis(
                severity="TICKET",
                root_cause_category="RETRIEVAL_CORPUS_DRIFT",
                summary="High zero-citation ratio indicates silent RAG retrieval or query drift.",
                availability_burn_rate_long=avail_long,
                availability_burn_rate_short=avail_short,
                latency_burn_rate_long=lat_long,
                latency_burn_rate_short=lat_short,
                zero_citation_ratio=round(zero_cit_ratio, 4),
                rate_limited_ratio=round(limited_ratio, 4),
                runbook_actions=(
                    "Execute 'uv run traffic-law-qa dataops-audit' to verify corpus integrity.",
                    "Execute 'uv run traffic-law-qa ablation' to check embedding or lexicon drift.",
                    "Retain previous QDRANT_COLLECTION if a recent reindex caused regression.",
                ),
            )

        if limited_ratio > self._policy.max_rate_limited_ratio:
            return IncidentDiagnosis(
                severity="TICKET",
                root_cause_category="TRAFFIC_ABUSE_SPIKE",
                summary="Elevated HTTP 429 ratio indicates burst abuse or undersized client quota.",
                availability_burn_rate_long=avail_long,
                availability_burn_rate_short=avail_short,
                latency_burn_rate_long=lat_long,
                latency_burn_rate_short=lat_short,
                zero_citation_ratio=round(zero_cit_ratio, 4),
                rate_limited_ratio=round(limited_ratio, 4),
                runbook_actions=(
                    "Inspect Cloud Armor or edge proxy client IP concentration.",
                    "Verify sliding-window quota settings in configs/app.toml.",
                ),
            )

        return IncidentDiagnosis(
            severity="HEALTHY",
            root_cause_category="NONE",
            summary="Availability, tail latency, RAG grounding signals within SLO budgets.",
            availability_burn_rate_long=avail_long,
            availability_burn_rate_short=avail_short,
            latency_burn_rate_long=lat_long,
            latency_burn_rate_short=lat_short,
            zero_citation_ratio=round(zero_cit_ratio, 4),
            rate_limited_ratio=round(limited_ratio, 4),
            runbook_actions=(),
        )

    @staticmethod
    def _burn_rate(bad_events: int, total_events: int, allowed_error_rate: float) -> float:
        if total_events <= 0:
            return 0.0
        observed = bad_events / total_events
        return round(observed / max(1e-6, allowed_error_rate), 4)

    def _window_severity(self, long_burn: float, short_burn: float) -> str:
        if long_burn >= self._policy.page_burn_rate and short_burn >= self._policy.page_burn_rate:
            return "PAGE"
        if (
            long_burn >= self._policy.ticket_burn_rate
            and short_burn >= self._policy.ticket_burn_rate
        ):
            return "TICKET"
        return "HEALTHY"

    @staticmethod
    def _max_severity(first: str, second: str) -> str:
        rank = {"HEALTHY": 0, "TICKET": 1, "PAGE": 2}
        return first if rank[first] >= rank[second] else second

    @staticmethod
    def _localize_slo_fault(
        lw: WindowMetrics,
        sw: WindowMetrics,
        avail_severity: str,
    ) -> tuple[str, str, tuple[str, ...]]:
        if sw.avg_generate_ms >= sw.avg_retrieve_ms and sw.avg_generate_ms > 0.0:
            return (
                "UPSTREAM_LLM_DEGRADATION",
                "Multi-window SLO burn driven by LLM generation stage latency or 503 failures.",
                (
                    "Check LiteLLM upstream provider status, quota, GEMINI_API_KEY validity.",
                    "Verify automatic extractive citation fallback in AnswerQueryUseCase.",
                    "Reduce generation timeout_seconds or switch LITELLM_MODEL if degraded.",
                ),
            )
        if sw.avg_retrieve_ms > 0.0:
            return (
                "VECTOR_STORE_LATENCY_OR_OUTAGE",
                "Multi-window SLO burn concentrated in hybrid Qdrant retrieval stage.",
                (
                    "Verify Qdrant Cloud cluster health, network RTT, QDRANT_KEY.",
                    "Confirm GatedReranker fast-exit gate is enabled in configs/retriever.toml.",
                ),
            )
        if avail_severity != "HEALTHY":
            return (
                "DEPENDENCY_AVAILABILITY_BREACH",
                "Elevated 5xx error budget burn detected across both long plus short windows.",
                (
                    "Inspect Cloud Run structured logs filtered by status>=500.",
                    "Verify PostgreSQL DATABASE_URL connectivity plus Qdrant reachability.",
                ),
            )
        return (
            "TAIL_LATENCY_SATURATION",
            "HTTP tail latency exceeded SLO budget across both observation windows.",
            (
                "Inspect Cloud Run instance CPU throttling plus max_instance_count.",
                "Verify Redis or memory cache hit ratio on recurring simple_legal queries.",
            ),
        )
