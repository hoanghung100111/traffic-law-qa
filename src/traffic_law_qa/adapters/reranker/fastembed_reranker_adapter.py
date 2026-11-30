"""FastEmbed cross-encoder reranker adapter validating finite relevance scores."""

from collections.abc import Sequence
from dataclasses import replace
from math import isfinite
from typing import Any

from traffic_law_qa.domain.entities import RetrievedChunk
from traffic_law_qa.domain.exceptions import DependencyUnavailableError, ValidationError


class FastEmbedRerankerAdapter:
    """Ranks candidate provisions using a cross-encoder relevance model."""

    def __init__(self, model: Any) -> None:
        self._model = model

    def rerank(self, query: str, chunks: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
        """Re-score chunks returning a descending score-sorted list."""
        texts = [chunk.text or chunk.text_preview for chunk in chunks]
        if any(not text.strip() for text in texts):
            raise ValidationError("Cannot rerank a chunk missing text")
        try:
            raw_scores = list(self._model.rerank(query, texts))
        except Exception as exc:  # noqa: BLE001
            raise DependencyUnavailableError("Cross-encoder reranker execution failed") from exc
        if len(raw_scores) != len(chunks) or not all(isfinite(float(s)) for s in raw_scores):
            raise ValidationError("Reranker returned invalid score array")
        scored = [
            replace(chunk, score=float(score))
            for chunk, score in zip(chunks, raw_scores, strict=True)
        ]
        return sorted(scored, key=lambda item: item.score, reverse=True)
