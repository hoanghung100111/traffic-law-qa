"""Application use case orchestrating query expansion, hybrid search, boost, PPR graph."""

from dataclasses import replace

from traffic_law_qa.domain.entities import RetrievalResult, RetrievedChunk
from traffic_law_qa.domain.exceptions import ValidationError
from traffic_law_qa.domain.legal_query_analyzer import AnalyzedQuery, LegalQueryAnalyzer
from traffic_law_qa.domain.legal_reference_graph import LegalReferenceGraph
from traffic_law_qa.domain.personalized_pagerank import PersonalizedPageRank
from traffic_law_qa.domain.source_router import SourceRouter
from traffic_law_qa.domain.structural_booster import StructuralBooster
from traffic_law_qa.domain.value_objects import LegalSource
from traffic_law_qa.ports.corpus_graph_port import ChunkLookupPort
from traffic_law_qa.ports.embedding_port import DenseEmbeddingPort, SparseEmbeddingPort
from traffic_law_qa.ports.reranker_port import RerankerPort
from traffic_law_qa.ports.search_port import HybridSearchPort


class RetrieveChunksUseCase:
    """Coordinates query analysis, hybrid search, structural boost, PageRank expansion."""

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
        ppr_damping: float = 0.22,
        ppr_iterations: int = 6,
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
        self._ppr = PersonalizedPageRank(damping=ppr_damping, iterations=ppr_iterations)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        source: LegalSource | None = None,
    ) -> RetrievalResult:
        """Retrieve ranked legal provisions with structural boost plus PPR graph."""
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
            final_chunks = self._expand_with_ppr(final_chunks, analyzed, top_k)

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

    def _expand_with_ppr(
        self,
        primary: list[RetrievedChunk],
        analyzed: AnalyzedQuery | None,
        top_k: int,
    ) -> list[RetrievedChunk]:
        graph = self._graph
        lookup = self._lookup
        assert graph is not None and lookup is not None
        if self._max_expanded <= 0:
            return primary
        seen = {chunk.chunk_id for chunk in primary}
        want_points = analyzed.asks_point_deduction if analyzed is not None else False
        want_forward = analyzed is not None and not analyzed.asks_fine

        seed_chunks = primary[:3]
        if (
            analyzed is not None
            and analyzed.explicit_dieu is not None
            and analyzed.explicit_khoan is not None
        ):
            direct_ids: list[str] = []
            for seed in seed_chunks:
                for rel_id in graph.related_chunk_ids(
                    seed.chunk_id,
                    include_point_deduction=want_points,
                    include_split_siblings=True,
                    include_forward_refs=False,
                ):
                    if rel_id not in seen and rel_id not in direct_ids:
                        direct_ids.append(rel_id)
            if direct_ids:
                fetched_direct = lookup.get_by_chunk_ids(direct_ids[: self._max_expanded])
                if fetched_direct:
                    anchor = primary[0].score
                    attached_direct = [
                        replace(item, score=round(max(0.01, anchor * 0.90), 6))
                        for item in fetched_direct
                    ]
                    return [*primary[:2], *attached_direct, *primary[2:]][:top_k]

        has_any_edge = any(
            bool(
                graph.weighted_neighbors(
                    chunk.chunk_id,
                    include_point_deduction=want_points,
                    include_split_siblings=True,
                    include_forward_refs=want_forward,
                )
            )
            for chunk in seed_chunks
        )
        if not has_any_edge:
            return primary

        seed_scores = {
            chunk.chunk_id: max(0.05, chunk.score) / (idx + 1)
            for idx, chunk in enumerate(seed_chunks)
        }
        ppr_ranks = self._ppr.propagate(
            seed_scores,
            lambda cid: graph.weighted_neighbors(
                cid,
                include_point_deduction=want_points,
                include_split_siblings=True,
                include_forward_refs=want_forward,
            ),
        )
        candidate_links = sorted(
            ((cid, mass) for cid, mass in ppr_ranks.items() if cid not in seen and mass > 0.005),
            key=lambda item: item[1],
            reverse=True,
        )
        extra_ids = [cid for cid, _ in candidate_links[: self._max_expanded]]
        if not extra_ids:
            return primary
        fetched = lookup.get_by_chunk_ids(extra_ids)
        if not fetched:
            return primary

        anchor_score = primary[min(1, len(primary) - 1)].score
        max_mass = max(mass for _, mass in candidate_links[: len(fetched)]) or 1.0
        mass_map = dict(candidate_links)
        attached = [
            replace(
                item,
                score=round(
                    max(
                        0.01,
                        anchor_score
                        * (0.85 + 0.12 * (mass_map.get(item.chunk_id, 0.0) / max_mass)),
                    ),
                    6,
                ),
            )
            for item in fetched
        ]
        merged = [*primary[:2], *attached, *primary[2:]]
        return merged[:top_k]

    def count_indexed_points(self) -> int | None:
        """Return total indexed point count from the backing vector store."""
        return self._search.count_points()
