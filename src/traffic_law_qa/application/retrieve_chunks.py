"""Application use case orchestrating hybrid retrieval with optional reranking."""

from traffic_law_qa.domain.entities import RetrievalResult
from traffic_law_qa.domain.exceptions import ValidationError
from traffic_law_qa.domain.source_router import SourceRouter
from traffic_law_qa.domain.value_objects import LegalSource
from traffic_law_qa.ports.embedding_port import DenseEmbeddingPort, SparseEmbeddingPort
from traffic_law_qa.ports.reranker_port import RerankerPort
from traffic_law_qa.ports.search_port import HybridSearchPort


class RetrieveChunksUseCase:
    """Coordinates query encoding, source routing, hybrid search, reranking."""

    def __init__(
        self,
        dense_embedder: DenseEmbeddingPort,
        sparse_embedder: SparseEmbeddingPort,
        source_router: SourceRouter,
        hybrid_search: HybridSearchPort,
        reranker: RerankerPort | None = None,
        candidate_multiplier: int = 3,
        max_candidates: int = 30,
        max_top_k: int = 50,
        min_specific_results: int = 2,
    ) -> None:
        if candidate_multiplier < 1 or max_candidates < 1 or max_top_k < 1:
            raise ValidationError("Invalid retrieval limits")
        self._dense = dense_embedder
        self._sparse = sparse_embedder
        self._router = source_router
        self._search = hybrid_search
        self._reranker = reranker
        self._candidate_multiplier = candidate_multiplier
        self._max_candidates = max_candidates
        self._max_top_k = max_top_k
        self._min_specific_results = min_specific_results

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        source: LegalSource | None = None,
    ) -> RetrievalResult:
        """Retrieve ranked legal provisions matching a natural-language question."""
        cleaned = query.strip()
        if not cleaned:
            raise ValidationError("Query cannot be empty")
        if not 1 <= top_k <= self._max_top_k:
            raise ValidationError(f"top_k out of range [1, {self._max_top_k}]")

        dense = self._dense.embed_query(cleaned)
        sparse = self._sparse.embed_query(cleaned)
        selected = source if source is not None else self._router.detect(dense)
        candidate_limit = (
            max(top_k, min(top_k * self._candidate_multiplier, self._max_candidates))
            if self._reranker is not None
            else top_k
        )
        chunks = self._search.search(dense, sparse, selected, candidate_limit)
        if (
            source is None
            and selected != LegalSource.ALL
            and len(chunks) < min(self._min_specific_results, top_k)
        ):
            selected = LegalSource.ALL
            chunks = self._search.search(dense, sparse, selected, candidate_limit)
        if self._reranker is not None and chunks:
            chunks = self._reranker.rerank(cleaned, chunks)
        return RetrievalResult(
            query=cleaned,
            source=selected,
            results=tuple(chunks[:top_k]),
        )

    def count_indexed_points(self) -> int | None:
        """Return total indexed point count from the backing vector store."""
        return self._search.count_points()
