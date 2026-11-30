"""Abstract port contract fetching specific legal chunks by canonical chunk_id."""

from collections.abc import Sequence
from typing import Protocol

from traffic_law_qa.domain.entities import RetrievedChunk


class ChunkLookupPort(Protocol):
    """Retrieves exact legal provisions by chunk_id for cross-reference expansion."""

    def get_by_chunk_ids(self, chunk_ids: Sequence[str]) -> list[RetrievedChunk]: ...
