"""Qdrant hybrid search adapter executing dense-sparse RRF fusion queries."""

from collections.abc import Sequence
from typing import Any

from qdrant_client.models import (
    FieldCondition,
    Filter,
    Fusion,
    FusionQuery,
    MatchValue,
    Prefetch,
    SparseVector,
)

from traffic_law_qa.domain.entities import RetrievedChunk
from traffic_law_qa.domain.exceptions import DependencyUnavailableError
from traffic_law_qa.domain.value_objects import LegalSource, SparseQuery


class QdrantSearchAdapter:
    """Queries Qdrant using Reciprocal Rank Fusion over dense plus sparse vectors."""

    def __init__(
        self,
        client: Any,
        collection: str,
        prefetch_multiplier: int = 2,
    ) -> None:
        self._client = client
        self._collection = collection
        self._prefetch_multiplier = prefetch_multiplier

    def search(
        self,
        dense: Sequence[float],
        sparse: SparseQuery,
        source: LegalSource,
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Execute hybrid query returning mapped domain RetrievedChunks."""
        condition = None
        if source != LegalSource.ALL:
            condition = Filter(
                must=[FieldCondition(key="loai_van_ban", match=MatchValue(value=str(source)))]
            )
        prefetch = [
            Prefetch(
                query=list(dense),
                using="dense",
                limit=top_k * self._prefetch_multiplier,
                filter=condition,
            ),
            Prefetch(
                query=SparseVector(indices=list(sparse.indices), values=list(sparse.values)),
                using="sparse",
                limit=top_k * self._prefetch_multiplier,
                filter=condition,
            ),
        ]
        try:
            response = self._client.query_points(
                collection_name=self._collection,
                prefetch=prefetch,
                query=FusionQuery(fusion=Fusion.RRF),
                limit=top_k,
                query_filter=condition,
                with_payload=True,
            )
        except Exception as exc:  # noqa: BLE001
            raise DependencyUnavailableError("Qdrant vector search failed") from exc

        chunks: list[RetrievedChunk] = []
        for point in response.points:
            payload = point.payload or {}
            chunks.append(
                RetrievedChunk(
                    chunk_id=str(payload["chunk_id"]),
                    score=float(point.score),
                    loai_van_ban=str(payload.get("loai_van_ban", "")),
                    so_hieu=str(payload.get("so_hieu", "")),
                    dieu_so=payload.get("dieu_so"),
                    dieu_ten=payload.get("dieu_ten"),
                    khoan_so=payload.get("khoan_so"),
                    muc_phat_tu=payload.get("muc_phat_tu"),
                    muc_phat_den=payload.get("muc_phat_den"),
                    referenced_dieu=tuple(payload.get("referenced_dieu") or ()),
                    text_preview=str(payload.get("text_preview", "")),
                    text=str(payload.get("text", "")),
                )
            )
        return chunks

    def count_points(self) -> int | None:
        """Return indexed point count from Qdrant collection metadata."""
        try:
            info = self._client.get_collection(self._collection)
            count = info.points_count
            return int(count) if count is not None else None
        except Exception as exc:  # noqa: BLE001
            raise DependencyUnavailableError("Qdrant health probe failed") from exc
