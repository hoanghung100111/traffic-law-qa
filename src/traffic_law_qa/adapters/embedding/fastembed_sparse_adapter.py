"""FastEmbed BM25 sparse lexical embedding adapter."""

from collections.abc import Sequence
from typing import Any

from traffic_law_qa.domain.exceptions import DependencyUnavailableError, ValidationError
from traffic_law_qa.domain.value_objects import SparseQuery


class FastEmbedSparseAdapter:
    """Computes sparse lexical vectors via FastEmbed SparseTextEmbedding."""

    def __init__(self, sparse_model: Any) -> None:
        self._model = sparse_model

    def embed_documents(self, texts: Sequence[str]) -> list[SparseQuery]:
        """Compute sparse BM25 vectors for a batch of texts."""
        if not texts:
            raise ValidationError("Texts cannot be empty")
        try:
            raw_vectors = list(self._model.embed(list(texts)))
        except Exception as exc:  # noqa: BLE001
            raise DependencyUnavailableError("Sparse lexical embedding failed") from exc
        return [
            SparseQuery(
                indices=tuple(int(i) for i in vec.indices.tolist()),
                values=tuple(float(v) for v in vec.values.tolist()),
            )
            for vec in raw_vectors
        ]

    def embed_query(self, query: str) -> SparseQuery:
        """Compute sparse BM25 vector for one query."""
        return self.embed_documents([query])[0]
