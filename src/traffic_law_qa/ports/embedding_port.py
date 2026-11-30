"""Abstract port contracts for dense semantic or sparse lexical vector encoding."""

from collections.abc import Sequence
from typing import Protocol

from traffic_law_qa.domain.value_objects import SparseQuery


class DenseEmbeddingPort(Protocol):
    """Encodes text sequences into fixed-dimension dense float vectors."""

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[tuple[float, ...]]: ...

    def embed_query(self, query: str) -> tuple[float, ...]: ...


class SparseEmbeddingPort(Protocol):
    """Encodes text sequences into sparse BM25-style lexical vectors."""

    def embed_documents(self, texts: Sequence[str]) -> list[SparseQuery]: ...

    def embed_query(self, query: str) -> SparseQuery: ...
