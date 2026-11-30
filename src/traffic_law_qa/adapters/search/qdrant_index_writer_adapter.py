"""Qdrant non-destructive index writer adapter refusing collection overwrites."""

from collections.abc import Sequence
from typing import Any

from qdrant_client.models import (
    Distance,
    Modifier,
    PointStruct,
    SparseIndexParams,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from traffic_law_qa.domain.entities import IndexRecord
from traffic_law_qa.domain.exceptions import DependencyUnavailableError, ValidationError


class QdrantIndexWriterAdapter:
    """Creates a brand-new Qdrant collection before writing hybrid vector batches."""

    def __init__(self, client: Any, collection: str) -> None:
        self._client = client
        self._collection = collection

    def create_fresh_collection(self, dimension: int) -> None:
        """Create collection with dense cosine plus IDF-weighted sparse vectors."""
        if self._client.collection_exists(self._collection):
            raise ValidationError(
                f"Collection '{self._collection}' already exists; choose a new collection name"
            )
        try:
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config={"dense": VectorParams(size=dimension, distance=Distance.COSINE)},
                sparse_vectors_config={
                    "sparse": SparseVectorParams(
                        index=SparseIndexParams(on_disk=False),
                        modifier=Modifier.IDF,
                    )
                },
            )
        except Exception as exc:  # noqa: BLE001
            raise DependencyUnavailableError("Failed creating Qdrant collection") from exc

    def write_batch(self, records: Sequence[IndexRecord]) -> None:
        """Upsert a validated batch of IndexRecords into Qdrant."""
        points = [
            PointStruct(
                id=record.point_id,
                vector={
                    "dense": list(record.dense),
                    "sparse": SparseVector(
                        indices=list(record.sparse.indices),
                        values=list(record.sparse.values),
                    ),
                },
                payload=record.payload,
            )
            for record in records
        ]
        try:
            self._client.upsert(collection_name=self._collection, points=points)
        except Exception as exc:  # noqa: BLE001
            raise DependencyUnavailableError("Failed upserting Qdrant batch") from exc
