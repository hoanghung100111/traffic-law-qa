"""Opt-in Langfuse LLM trace observer with automatic PII redaction and graceful no-op."""

import importlib
import logging
import os
from typing import Any

from traffic_law_qa.domain.legal_answer_verifier import LegalAnswerVerifier

logger = logging.getLogger(__name__)


class LangfuseObserverAdapter:
    """Forwards redacted RAG traces and user feedback to Langfuse when explicitly configured."""

    def __init__(
        self,
        public_key: str | None = None,
        secret_key: str | None = None,
        host: str | None = None,
        client: Any = None,
    ) -> None:
        self._client = client
        if self._client is None:
            pub = (public_key or os.environ.get("LANGFUSE_PUBLIC_KEY", "")).strip()
            sec = (secret_key or os.environ.get("LANGFUSE_SECRET_KEY", "")).strip()
            base_host = (host or os.environ.get("LANGFUSE_HOST", "")).strip() or None
            if pub and sec:
                try:
                    mod = importlib.import_module("langfuse")
                    langfuse_cls = getattr(mod, "Langfuse", None)
                    if langfuse_cls is not None:
                        kwargs: dict[str, Any] = {"public_key": pub, "secret_key": sec}
                        if base_host:
                            kwargs["host"] = base_host
                        self._client = langfuse_cls(**kwargs)
                except Exception:  # noqa: BLE001
                    logger.warning("Langfuse SDK unavailable; running trace observer in no-op mode")
                    self._client = None

    @property
    def enabled(self) -> bool:
        """Return True when a live Langfuse client is active."""
        return self._client is not None

    def record_rag_trace(
        self,
        *,
        trace_id: str,
        query: str,
        answer: str,
        query_class: str,
        citations: tuple[str, ...],
        verified: bool,
        latency_ms: float,
        cache_hit: bool,
    ) -> None:
        """Emit a PII-redacted RAG trace without ever raising into the serving path."""
        if self._client is None:
            return
        try:
            self._client.trace(
                id=trace_id,
                name="traffic_law_qa_query",
                input=LegalAnswerVerifier.redact_pii(query),
                output=LegalAnswerVerifier.redact_pii(answer),
                metadata={
                    "query_class": query_class,
                    "citations_count": len(citations),
                    "verified": verified,
                    "latency_ms": round(latency_ms, 2),
                    "cache_hit": cache_hit,
                },
            )
        except Exception:  # noqa: BLE001
            logger.debug("Langfuse trace emission skipped due to client error", exc_info=True)

    def flush(self) -> None:
        """Flush buffered traces on graceful shutdown."""
        if self._client is None:
            return
        try:
            flush_fn = getattr(self._client, "flush", None)
            if callable(flush_fn):
                flush_fn()
        except Exception:  # noqa: BLE001
            logger.debug("Langfuse flush failed during shutdown", exc_info=True)
