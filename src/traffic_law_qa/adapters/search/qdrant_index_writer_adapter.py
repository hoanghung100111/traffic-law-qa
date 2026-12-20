"""Qdrant non-destructive quantized index writer with atomic alias cutover."""

import re
from collections.abc import Sequence
from typing import Any, Literal

from qdrant_client.models import (
    BinaryQuantization,
    BinaryQuantizationConfig,
    CreateAlias,
    CreateAliasOperation,
    DeleteAlias,
    DeleteAliasOperation,
    Distance,
    Modifier,
    PayloadSchemaType,
    PointStruct,
    ScalarQuantization,
    ScalarQuantizationConfig,
    ScalarType,
    SparseIndexParams,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from traffic_law_qa.domain.entities import IndexRecord
from traffic_law_qa.domain.exceptions import DependencyUnavailableError, ValidationError

_SLUG_RE = re.compile(r"[^a-z0-9]+")


class QdrantIndexWriterAdapter:
    """Creates immutable Qdrant collections with optional quantization plus alias swaps."""

    def __init__(
        self,
        client: Any,
        collection: str,
        quantization: Literal["none", "int8", "binary"] = "none",
    ) -> None:
        self._client = client
        self._collection = collection
        self._quantization = quantization

    @staticmethod
    def build_versioned_collection_name(
        base_collection: str,
        embedding_model: str,
        dimension: int,
        corpus_sha256: str,
    ) -> str:
        """Build deterministic shadow collection name pinning model, dim, corpus hash."""
        slug = _SLUG_RE.sub("_", embedding_model.lower()).strip("_")[-28:] or "model"
        sha8 = corpus_sha256[:8] if corpus_sha256 else "unhashed"
        return f"{base_collection}__{slug}__{dimension}d__{sha8}"

    def create_fresh_collection(self, dimension: int) -> None:
        """Create collection with dense cosine, optional RAM quantization, sparse IDF."""
        if self._client.collection_exists(self._collection):
            raise ValidationError(
                f"Collection '{self._collection}' already exists; choose a new collection name"
            )
        quant_cfg: Any = None
        if self._quantization == "int8":
            quant_cfg = ScalarQuantization(
                scalar=ScalarQuantizationConfig(
                    type=ScalarType.INT8,
                    quantile=0.99,
                    always_ram=True,
                )
            )
        elif self._quantization == "binary":
            quant_cfg = BinaryQuantization(binary=BinaryQuantizationConfig(always_ram=True))

        create_kwargs: dict[str, Any] = {
            "collection_name": self._collection,
            "vectors_config": {"dense": VectorParams(size=dimension, distance=Distance.COSINE)},
            "sparse_vectors_config": {
                "sparse": SparseVectorParams(
                    index=SparseIndexParams(on_disk=False),
                    modifier=Modifier.IDF,
                )
            },
        }
        if quant_cfg is not None:
            create_kwargs["quantization_config"] = quant_cfg

        try:
            self._client.create_collection(**create_kwargs)
            self._ensure_payload_indexes()
        except Exception as exc:  # noqa: BLE001
            raise DependencyUnavailableError("Failed creating Qdrant collection") from exc

    def _ensure_payload_indexes(self) -> None:
        """Initialize statutory metadata payload indexes before bulk vector ingestion."""
        create_idx = getattr(self._client, "create_payload_index", None)
        if not callable(create_idx):
            return
        for field_name, schema in (
            ("loai_van_ban", PayloadSchemaType.KEYWORD),
            ("so_hieu", PayloadSchemaType.KEYWORD),
            ("dieu_so", PayloadSchemaType.INTEGER),
        ):
            create_idx(
                collection_name=self._collection,
                field_name=field_name,
                field_schema=schema,
            )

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

    def switch_alias(
        self,
        alias_name: str,
        target_collection: str | None = None,
        previous_collection: str | None = None,
    ) -> None:
        """Atomically repoint a live Qdrant alias to a newly validated shadow collection."""
        destination = target_collection or self._collection
        if not alias_name.strip():
            raise ValidationError("Alias name cannot be empty")
        actions: list[Any] = []
        if previous_collection:
            actions.append(DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=alias_name)))
        actions.append(
            CreateAliasOperation(
                create_alias=CreateAlias(
                    collection_name=destination,
                    alias_name=alias_name,
                )
            )
        )
        try:
            self._client.update_collection_aliases(change_aliases_operations=actions)
        except Exception as exc:  # noqa: BLE001
            raise DependencyUnavailableError("Failed switching Qdrant collection alias") from exc
