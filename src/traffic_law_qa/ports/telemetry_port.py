"""Abstract port contract recording redacted HTTP, streaming, RAG runtime telemetry."""

from typing import Literal, Protocol

from traffic_law_qa.domain.value_objects import QueryClass, StageTimings

StreamLifecycleEvent = Literal["open", "close", "cancel", "error"]


class TelemetryPort(Protocol):
    """Records redacted request or RAG execution signals for SRE/AIOps monitoring."""

    def record_http_request(
        self,
        status_code: int,
        duration_ms: float,
        now: float | None = None,
    ) -> None: ...

    def record_rag_outcome(
        self,
        query_class: QueryClass,
        cache_hit: bool,
        citation_count: int,
        timings: StageTimings,
        now: float | None = None,
    ) -> None: ...
