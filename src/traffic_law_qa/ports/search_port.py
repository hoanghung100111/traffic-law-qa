"""Abstract port contracts for hybrid vector search or index batch writing."""

from collections.abc import Sequence
from typing import Protocol

from traffic_law_qa.domain.entities import IndexRecord, RetrievalResult, RetrievedChunk
from traffic_law_qa.domain.value_objects import LegalSource, SparseQuery


class HybridSearchPort(Protocol):
    """Executes dense-sparse fusion search filtered by legal document source."""

    def search(
        self,
        dense: Sequence[float],
        sparse: SparseQuery,
        source: LegalSource,
        top_k: int,
    ) -> list[RetrievedChunk]: ...

    def count_points(self) -> int | None: ...


class ChunkRetrievalPort(Protocol):
    """Executes end-to-end chunk retrieval for a natural-language query."""

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        source: LegalSource | None = None,
    ) -> RetrievalResult: ...


class IndexWriterPort(Protocol):
    """Creates a fresh vector collection before persisting indexed batches."""

    def create_fresh_collection(self, dimension: int) -> None: ...

    def write_batch(self, records: Sequence[IndexRecord]) -> None: ...
