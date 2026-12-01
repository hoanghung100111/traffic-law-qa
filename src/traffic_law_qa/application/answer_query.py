"""Application use case coordinating 4-tier caching, conformal routing, RAG synthesis."""

import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace

from traffic_law_qa.domain.answer_formatter import LegalAnswerFormatter
from traffic_law_qa.domain.entities import Answer, RetrievedChunk
from traffic_law_qa.domain.exceptions import DependencyUnavailableError, ValidationError
from traffic_law_qa.domain.legal_query_analyzer import LegalQueryAnalyzer
from traffic_law_qa.domain.query_classifier import QueryClassifier
from traffic_law_qa.domain.semantic_cache import GuardedSemanticCache
from traffic_law_qa.domain.value_objects import QueryClass, QueryDifficulty, StageTimings
from traffic_law_qa.ports.cache_port import AnswerCachePort
from traffic_law_qa.ports.embedding_port import DenseEmbeddingPort
from traffic_law_qa.ports.llm_port import LegalAgentPort, TextGenerationPort
from traffic_law_qa.ports.query_classification_port import QueryClassificationPort
from traffic_law_qa.ports.search_port import ChunkRetrievalPort
from traffic_law_qa.ports.telemetry_port import TelemetryPort


class AnswerQueryUseCase:
    """Orchestrates end-to-end question answering with guarded cache plus tiered LLM calls."""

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
        semantic_cache: GuardedSemanticCache | None = None,
        medium_synthesizer: TextGenerationPort | None = None,
        synthesizer_prompt: str = "",
        jev_escalation_only: bool = False,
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
        self._semantic_cache = semantic_cache
        self._medium_synthesizer = medium_synthesizer
        self._synthesizer_prompt = synthesizer_prompt
        self._jev_escalation_only = jev_escalation_only

    def execute(self, query: str, *, use_cache: bool = True) -> Answer:
        """Process a legal question returning a grounded Answer with stage timings."""
        start_total = time.perf_counter()
        cleaned = query.strip()
        if not cleaned or len(cleaned) > self._max_query_length:
            raise ValidationError("Query must be non-empty within permitted length")

        analyzed = self._analyzer.analyze(cleaned) if self._analyzer is not None else None
        cache_key = analyzed.canonical_key if analyzed is not None else cleaned
        embed_target = analyzed.expanded_query if analyzed is not None else cleaned
        shared_vector: tuple[float, ...] | None = None

        cache_ms = 0.0
        if use_cache:
            cache_start = time.perf_counter()
            cached = self._cache.get(cache_key)
            if cached is None and self._semantic_cache is not None:
                shared_vector = self._embedder.embed_query(embed_target)
                cached = self._semantic_cache.get(shared_vector, analyzed)
            cache_ms = round((time.perf_counter() - cache_start) * 1000, 3)
            if cached is not None:
                total_ms = round((time.perf_counter() - start_total) * 1000, 3)
                hit_answer = replace(
                    cached,
                    query=cleaned,
                    cache_hit=True,
                    timings=StageTimings(cache_ms=cache_ms, total_ms=total_ms),
                )
                self._emit_telemetry(hit_answer, cache_hit=True)
                return hit_answer

        classify_start = time.perf_counter()
        query_class, difficulty, shared_vector = self._classify_query(
            cleaned=cleaned,
            embed_target=embed_target,
            existing_vector=shared_vector,
        )
        classify_ms = round((time.perf_counter() - classify_start) * 1000, 3)

        if query_class == QueryClass.OUT_OF_SCOPE:
            total_ms = round((time.perf_counter() - start_total) * 1000, 3)
            oos_timings = StageTimings(
                cache_ms=cache_ms,
                classify_ms=classify_ms,
                total_ms=total_ms,
            )
            oos_ans = Answer(
                query=cleaned,
                answer=self._out_of_scope,
                query_class=query_class,
                timings=oos_timings,
            )
            self._emit_telemetry(oos_ans, cache_hit=False)
            return oos_ans

        retrieve_ms = 0.0
        generate_ms = 0.0
        should_cache = False

        if query_class == QueryClass.SIMPLE_LEGAL:
            ret_start = time.perf_counter()
            retrieved = self._retriever.retrieve(cleaned)
            retrieve_ms = round((time.perf_counter() - ret_start) * 1000, 3)
            answer = self._formatter.format_direct_answer(cleaned, retrieved.results, query_class)
            should_cache = bool(retrieved.results)
        elif difficulty == QueryDifficulty.MEDIUM and self._medium_synthesizer is not None:
            ret_start = time.perf_counter()
            chunks_map = self._retrieve_medium_evidence(cleaned)
            retrieve_ms = round((time.perf_counter() - ret_start) * 1000, 3)
            gen_start = time.perf_counter()
            try:
                answer = self._synthesize_medium_single_pass(cleaned, chunks_map)
                generate_ms = round((time.perf_counter() - gen_start) * 1000, 3)
                should_cache = bool(answer.citations)
            except DependencyUnavailableError:
                generate_ms = round((time.perf_counter() - gen_start) * 1000, 3)
                flat = [c for group in chunks_map.values() for c in group]
                answer = self._formatter.format_direct_answer(
                    cleaned,
                    flat,
                    QueryClass.COMPLEX_LEGAL,
                )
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
            if self._semantic_cache is not None:
                vec = shared_vector or self._embedder.embed_query(embed_target)
                self._semantic_cache.put(cache_key, vec, analyzed, final_answer)
        self._emit_telemetry(final_answer, cache_hit=False)
        return final_answer

    def execute_stream(self, query: str, *, use_cache: bool = True) -> Iterator[dict[str, object]]:
        """Yield structured SSE events delivering fast metadata plus answer chunks."""
        answer = self.execute(query, use_cache=use_cache)
        yield {
            "event": "metadata",
            "query_class": str(answer.query_class),
            "difficulty": str(answer.difficulty) if answer.difficulty else None,
            "cache_hit": answer.cache_hit,
            "citations": list(answer.citations),
        }
        words = answer.answer.split(" ")
        step = max(1, min(8, len(words)))
        for idx in range(0, len(words), step):
            piece = " ".join(words[idx : idx + step])
            suffix = " " if (idx + step) < len(words) else ""
            yield {"event": "delta", "content": f"{piece}{suffix}"}
        yield {
            "event": "done",
            "latency_ms": answer.timings.total_ms,
            "stage_timings_ms": {k: float(v) for k, v in asdict(answer.timings).items()},
        }

    def _classify_query(
        self,
        *,
        cleaned: str,
        embed_target: str,
        existing_vector: tuple[float, ...] | None,
    ) -> tuple[QueryClass, QueryDifficulty | None, tuple[float, ...] | None]:
        if self._jev_classifier is not None and not self._jev_escalation_only:
            decision = self._jev_classifier.classify(cleaned)
            if decision is not None:
                return decision.query_class, decision.difficulty, existing_vector

        by_kw = self._classifier.classify_by_keywords(cleaned)
        if by_kw is not None:
            diff = (
                self._classifier.infer_difficulty(cleaned, by_kw)
                if not self._jev_classifier
                else None
            )
            return by_kw, diff, existing_vector

        vec = existing_vector or self._embedder.embed_query(embed_target)
        assessment = self._classifier.assess(vec, cleaned)
        if (
            self._jev_classifier is not None
            and self._jev_escalation_only
            and not assessment.is_certain
        ):
            escalated = self._jev_classifier.classify(cleaned)
            if escalated is not None:
                return escalated.query_class, escalated.difficulty, vec
        diff_out = (
            assessment.difficulty
            if self._jev_classifier is None or self._jev_escalation_only
            else None
        )
        return assessment.query_class, diff_out, vec

    def _retrieve_medium_evidence(self, cleaned: str) -> dict[str, list[RetrievedChunk]]:
        lowered = cleaned.lower()
        both_vehicles = ("xe máy" in lowered or "mô tô" in lowered) and "ô tô" in lowered
        if not both_vehicles:
            res = self._retriever.retrieve(cleaned, top_k=5)
            return {cleaned: list(res.results)}

        sub_queries = [f"{cleaned} đối với xe máy", f"{cleaned} đối với xe ô tô"]
        with ThreadPoolExecutor(max_workers=2) as pool:
            pairs = list(
                pool.map(
                    lambda sq: (sq, list(self._retriever.retrieve(sq, top_k=3).results)),
                    sub_queries,
                )
            )
        return dict(pairs)

    def _synthesize_medium_single_pass(
        self,
        cleaned: str,
        chunks_map: dict[str, list[RetrievedChunk]],
    ) -> Answer:
        assert self._medium_synthesizer is not None
        has_any = any(bool(items) for items in chunks_map.values())
        if not has_any:
            return self._formatter.format_direct_answer(cleaned, (), QueryClass.COMPLEX_LEGAL)
        context, citations = LegalAnswerFormatter.build_synthesis_context(chunks_map)
        prompt = (
            f"{self._synthesizer_prompt}\n\n"
            f"Câu hỏi: {cleaned}\n\n"
            f"Văn bản pháp luật:\n{context}\n\n"
            "Trả lời:"
        )
        text = self._medium_synthesizer.generate(prompt)
        return Answer(
            query=cleaned,
            answer=text,
            query_class=QueryClass.COMPLEX_LEGAL,
            citations=citations,
        )

    def _emit_telemetry(self, answer: Answer, *, cache_hit: bool) -> None:
        if self._telemetry is not None:
            self._telemetry.record_rag_outcome(
                answer.query_class,
                cache_hit,
                len(answer.citations),
                answer.timings,
            )
