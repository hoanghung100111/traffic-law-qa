"""Application use case orchestrating query expansion, hybrid search, boost, graph."""

from dataclasses import replace

from traffic_law_qa.domain.entities import RetrievalResult, RetrievedChunk
from traffic_law_qa.domain.exceptions import ValidationError
from traffic_law_qa.domain.legal_query_analyzer import AnalyzedQuery, LegalQueryAnalyzer
from traffic_law_qa.domain.legal_reference_graph import LegalReferenceGraph
from traffic_law_qa.domain.source_router import SourceRouter
from traffic_law_qa.domain.structural_booster import StructuralBooster
from traffic_law_qa.domain.value_objects import LegalSource
from traffic_law_qa.ports.corpus_graph_port import ChunkLookupPort
from traffic_law_qa.ports.embedding_port import DenseEmbeddingPort, SparseEmbeddingPort
from traffic_law_qa.ports.reranker_port import RerankerPort
from traffic_law_qa.ports.search_port import HybridSearchPort


class RetrieveChunksUseCase:
    """Coordinates query analysis, hybrid RRF search, structural boost, graph expansion."""

    def __init__(
        self,
        dense_embedder: DenseEmbeddingPort,
        sparse_embedder: SparseEmbeddingPort,
        source_router: SourceRouter,
        hybrid_search: HybridSearchPort,
        reranker: RerankerPort | None = None,
        query_analyzer: LegalQueryAnalyzer | None = None,
        structural_booster: StructuralBooster | None = None,
        reference_graph: LegalReferenceGraph | None = None,
        chunk_lookup: ChunkLookupPort | None = None,
        max_expanded_chunks: int = 2,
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
        self._analyzer = query_analyzer
        self._booster = structural_booster
        self._graph = reference_graph
        self._lookup = chunk_lookup
        self._max_expanded = max_expanded_chunks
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
        """Retrieve ranked legal provisions with structural boost plus reference graph."""
        cleaned = query.strip()
        if not cleaned:
            raise ValidationError("Query cannot be empty")
        if not 1 <= top_k <= self._max_top_k:
            raise ValidationError(f"top_k out of range [1, {self._max_top_k}]")

        analyzed = self._analyzer.analyze(cleaned) if self._analyzer is not None else None
        search_text = analyzed.expanded_query if analyzed is not None else cleaned

        dense = self._dense.embed_query(search_text)
        sparse = self._sparse.embed_query(search_text)
        selected = self._select_source(source, analyzed, dense)

        needs_pool = self._reranker is not None or self._booster is not None
        candidate_limit = (
            max(top_k + 5, min(top_k * self._candidate_multiplier, self._max_candidates))
            if needs_pool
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

        if analyzed is not None and self._booster is not None and chunks:
            chunks = self._booster.rerank_by_structure(analyzed, chunks)

        if self._reranker is not None and chunks:
            chunks = self._reranker.rerank(search_text, chunks)

        final_chunks = chunks[:top_k]
        if self._graph is not None and self._lookup is not None and final_chunks:
            final_chunks = self._expand_references(final_chunks, analyzed, top_k)

        return RetrievalResult(
            query=cleaned,
            source=selected,
            results=tuple(final_chunks),
        )

    def _select_source(
        self,
        explicit_source: LegalSource | None,
        analyzed: AnalyzedQuery | None,
        dense: tuple[float, ...],
    ) -> LegalSource:
        if explicit_source is not None:
            return explicit_source
        if analyzed is not None:
            if analyzed.explicit_so_hieu:
                if "NĐ-CP" in analyzed.explicit_so_hieu:
                    return LegalSource.NGHI_DINH
                if "QH" in analyzed.explicit_so_hieu:
                    return LegalSource.LUAT
            if analyzed.asks_fine or analyzed.asks_point_deduction:
                return LegalSource.NGHI_DINH
        return self._router.detect(dense)

    def _expand_references(
        self,
        primary: list[RetrievedChunk],
        analyzed: AnalyzedQuery | None,
        top_k: int,
    ) -> list[RetrievedChunk]:
        assert self._graph is not None and self._lookup is not None
        seen = {chunk.chunk_id for chunk in primary}
        want_points = analyzed.asks_point_deduction if analyzed is not None else False
        extra_ids: list[str] = []
        for top_chunk in primary[:2]:
            linked = self._graph.related_chunk_ids(
                top_chunk.chunk_id,
                include_point_deduction=want_points,
                include_split_siblings=True,
            )
            for cid in linked:
                if cid not in seen and cid not in extra_ids:
                    extra_ids.append(cid)
                if len(extra_ids) >= self._max_expanded:
                    break
            if len(extra_ids) >= self._max_expanded:
                break

        if not extra_ids:
            return primary
        fetched = self._lookup.get_by_chunk_ids(extra_ids)
        if not fetched:
            return primary
        third_score = max(0.01, primary[min(1, len(primary) - 1)].score - 0.01)
        attached = [replace(item, score=third_score) for item in fetched]
        merged = [*primary[:2], *attached, *primary[2:]]
        return merged[:top_k]

    def count_indexed_points(self) -> int | None:
        """Return total indexed point count from the backing vector store."""
        return self._search.count_points()
