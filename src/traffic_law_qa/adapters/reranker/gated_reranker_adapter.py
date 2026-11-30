"""Confidence-gated reranker adapter skipping cross-encoder on clear winners."""

from collections.abc import Sequence

from traffic_law_qa.domain.entities import RetrievedChunk
from traffic_law_qa.ports.reranker_port import RerankerPort


class GatedRerankerAdapter:
    """Invokes cross-encoder only when top candidate margin falls below threshold."""

    def __init__(
        self,
        inner: RerankerPort,
        *,
        fast_exit_enabled: bool = True,
        fast_exit_margin: float = 0.25,
    ) -> None:
        self._inner = inner
        self._fast_exit_enabled = fast_exit_enabled
        self._margin = fast_exit_margin

    def rerank(self, query: str, chunks: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
        """Return chunks unchanged on high-margin winner or delegate to cross-encoder."""
        if len(chunks) <= 1:
            return list(chunks)
        if self._fast_exit_enabled and (chunks[0].score - chunks[1].score) >= self._margin:
            return list(chunks)
        return self._inner.rerank(query, chunks)
