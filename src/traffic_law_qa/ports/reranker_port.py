"""Abstract port contract for cross-encoder relevance reranking."""

from collections.abc import Sequence
from typing import Protocol

from traffic_law_qa.domain.entities import RetrievedChunk


class RerankerPort(Protocol):
    """Re-scores candidate legal chunks against a user query."""

    def rerank(self, query: str, chunks: Sequence[RetrievedChunk]) -> list[RetrievedChunk]: ...
