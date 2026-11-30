"""Application use case coordinating caching, intent routing, retrieval, stage latency."""

import time
from dataclasses import replace

from traffic_law_qa.domain.answer_formatter import LegalAnswerFormatter
from traffic_law_qa.domain.entities import Answer
from traffic_law_qa.domain.exceptions import DependencyUnavailableError, ValidationError
from traffic_law_qa.domain.legal_query_analyzer import LegalQueryAnalyzer
from traffic_law_qa.domain.query_classifier import QueryClassifier
from traffic_law_qa.domain.value_objects import QueryClass, StageTimings
from traffic_law_qa.ports.cache_port import AnswerCachePort
from traffic_law_qa.ports.embedding_port import DenseEmbeddingPort
from traffic_law_qa.ports.llm_port import LegalAgentPort
from traffic_law_qa.ports.query_classification_port import QueryClassificationPort
from traffic_law_qa.ports.search_port import ChunkRetrievalPort
from traffic_law_qa.ports.telemetry_port import TelemetryPort


class AnswerQueryUseCase:
    """Orchestrates end-to-end question answering while measuring per-stage latency."""

    def __init__(
        self,
        cache: AnswerCachePort,
        classifier: QueryClassifier,
        dense_embedder: DenseEmbeddingPort,
        retriever: ChunkRetrievalPort,
        legal_agent: LegalAgentPort,
        formatter: LegalAnswerFormatter,
        out_of_scope_answer: str,
        max_query_length: int = 2000,
        query_analyzer: LegalQueryAnalyzer | None = None,
        telemetry: TelemetryPort | None = None,
        jev_classifier: QueryClassificationPort | None = None,
    ) -> None:
        self._cache = cache
        self._classifier = classifier
        self._embedder = dense_embedder
        self._retriever = retriever
        self._agent = legal_agent
        self._formatter = formatter
        self._out_of_scope = out_of_scope_answer
        self._max_query_length = max_query_length
        self._analyzer = query_analyzer
        self._telemetry = telemetry
        self._jev_classifier = jev_classifier

    def execute(self, query: str, *, use_cache: bool = True) -> Answer:
        """Process a legal question returning a grounded Answer with stage timings."""
        start_total = time.perf_counter()
        cleaned = query.strip()
        if not cleaned or len(cleaned) > self._max_query_length:
            raise ValidationError("Query must be non-empty within permitted length")

        cache_key = (
            self._analyzer.canonical_cache_key(cleaned) if self._analyzer is not None else cleaned
        )
        cache_ms = 0.0
        if use_cache:
            cache_start = time.perf_counter()
            cached = self._cache.get(cache_key)
            cache_ms = round((time.perf_counter() - cache_start) * 1000, 3)
            if cached is not None:
                total_ms = round((time.perf_counter() - start_total) * 1000, 3)
                hit_answer = replace(
                    cached,
                    query=cleaned,
                    cache_hit=True,
                    timings=StageTimings(cache_ms=cache_ms, total_ms=total_ms),
                )
                if self._telemetry is not None:
                    self._telemetry.record_rag_outcome(
                        hit_answer.query_class,
                        True,
                        len(hit_answer.citations),
                        hit_answer.timings,
                    )
                return hit_answer

        classify_start = time.perf_counter()
        decision = self._jev_classifier.classify(cleaned) if self._jev_classifier else None
        difficulty = decision.difficulty if decision else None
        if decision is not None:
            query_class = decision.query_class
        else:
            local_class = self._classifier.classify_by_keywords(cleaned)
            if local_class is None:
                vector = self._embedder.embed_query(cleaned)
                local_class = self._classifier.classify_by_embedding(vector, cleaned)
            query_class = local_class
        classify_ms = round((time.perf_counter() - classify_start) * 1000, 3)

        if query_class == QueryClass.OUT_OF_SCOPE:
            total_ms = round((time.perf_counter() - start_total) * 1000, 3)
            oos_timings = StageTimings(
                cache_ms=cache_ms,
                classify_ms=classify_ms,
                total_ms=total_ms,
            )
            if self._telemetry is not None:
                self._telemetry.record_rag_outcome(query_class, False, 0, oos_timings)
            return Answer(
                query=cleaned,
                answer=self._out_of_scope,
                query_class=query_class,
                timings=oos_timings,
            )

        retrieve_ms = 0.0
        generate_ms = 0.0
        should_cache = False

        if query_class == QueryClass.SIMPLE_LEGAL:
            ret_start = time.perf_counter()
            retrieved = self._retriever.retrieve(cleaned)
            retrieve_ms = round((time.perf_counter() - ret_start) * 1000, 3)
            answer = self._formatter.format_direct_answer(cleaned, retrieved.results, query_class)
            should_cache = bool(retrieved.results)
        else:
            gen_start = time.perf_counter()
            try:
                answer = self._agent.answer_complex_query(cleaned)
                generate_ms = round((time.perf_counter() - gen_start) * 1000, 3)
                should_cache = bool(answer.citations)
            except DependencyUnavailableError:
                generate_ms = round((time.perf_counter() - gen_start) * 1000, 3)
                ret_start = time.perf_counter()
                retrieved = self._retriever.retrieve(cleaned)
                retrieve_ms = round((time.perf_counter() - ret_start) * 1000, 3)
                answer = self._formatter.format_direct_answer(
                    cleaned,
                    retrieved.results,
                    QueryClass.COMPLEX_LEGAL,
                )
                should_cache = False

        total_ms = round((time.perf_counter() - start_total) * 1000, 3)
        final_answer = replace(
            answer,
            difficulty=difficulty,
            timings=StageTimings(
                cache_ms=cache_ms,
                classify_ms=classify_ms,
                retrieve_ms=retrieve_ms,
                generate_ms=generate_ms,
                total_ms=total_ms,
            ),
        )
        if use_cache and should_cache:
            self._cache.put(cache_key, final_answer)
        if self._telemetry is not None:
            self._telemetry.record_rag_outcome(
                final_answer.query_class,
                False,
                len(final_answer.citations),
                final_answer.timings,
            )
        return final_answer
