"""Application use case coordinating 4-tier caching, conformal routing, RAG synthesis."""

import asyncio
import time
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from traffic_law_qa.application.async_stream_orchestrator import dispatch_tiered_stream_async
from traffic_law_qa.application.singleflight import SingleflightCoalescer
from traffic_law_qa.application.stream_orchestrator import (
    dispatch_tiered_stream,
    emit_instant_answer_events,
)
from traffic_law_qa.application.streaming_singleflight import AsyncStreamingSingleflight
from traffic_law_qa.application.tier_dispatcher import (
    classify_with_cascade,
    execute_in_scope_tier,
    retrieve_medium_dual_vehicle,
)
from traffic_law_qa.domain.answer_formatter import LegalAnswerFormatter
from traffic_law_qa.domain.entities import Answer
from traffic_law_qa.domain.exceptions import ValidationError
from traffic_law_qa.domain.legal_answer_verifier import LegalAnswerVerifier
from traffic_law_qa.domain.legal_query_analyzer import AnalyzedQuery, LegalQueryAnalyzer
from traffic_law_qa.domain.query_classifier import QueryClassifier
from traffic_law_qa.domain.semantic_cache import GuardedSemanticCache
from traffic_law_qa.domain.value_objects import QueryClass, StageTimings
from traffic_law_qa.ports.cache_port import AnswerCachePort
from traffic_law_qa.ports.embedding_port import DenseEmbeddingPort
from traffic_law_qa.ports.llm_port import LegalAgentPort, TextGenerationPort
from traffic_law_qa.ports.query_classification_port import QueryClassificationPort
from traffic_law_qa.ports.search_port import ChunkRetrievalPort
from traffic_law_qa.ports.telemetry_port import TelemetryPort


class AnswerQueryUseCase:
    """Orchestrates end-to-end question answering with guarded cache plus true streaming."""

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
        singleflight_enabled: bool = True,
        max_context_tokens: int = 2400,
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
        self._max_context_tokens = max_context_tokens
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="rag-medium")
        self._singleflight: SingleflightCoalescer[Answer] = SingleflightCoalescer(
            enabled=singleflight_enabled
        )
        self._stream_singleflight = AsyncStreamingSingleflight(enabled=singleflight_enabled)

    def close(self) -> None:
        """Release shared worker thread pool during graceful application shutdown."""
        self._pool.shutdown(wait=False)

    def execute(self, query: str, *, use_cache: bool = True) -> Answer:
        """Process a legal question returning a grounded Answer with stage timings."""
        start = time.perf_counter()
        cleaned = self._validate_query(query)
        analyzed = self._analyzer.analyze(cleaned) if self._analyzer is not None else None
        key = analyzed.canonical_key if analyzed is not None else cleaned
        target = analyzed.expanded_query if analyzed is not None else cleaned

        hit, cache_ms, vec = self._lookup_caches(cleaned, key, target, analyzed, use_cache, start)
        if hit is not None:
            return hit
        if not use_cache:
            return self._compute_uncached(
                cleaned, key, target, analyzed, vec, cache_ms, start, False
            )
        result, coalesced = self._singleflight.do(
            key,
            lambda: self._compute_uncached(
                cleaned, key, target, analyzed, vec, cache_ms, start, True
            ),
        )
        if coalesced:
            fn = getattr(self._telemetry, "record_singleflight_coalesced", None)
            if callable(fn):
                fn()
            tot = round((time.perf_counter() - start) * 1000.0, 3)
            return replace(
                result,
                query=cleaned,
                cache_hit=True,
                timings=replace(result.timings, total_ms=tot),
            )
        return result

    def execute_stream(self, query: str, *, use_cache: bool = True) -> Iterator[dict[str, object]]:
        """Yield incremental SSE events streaming tokens directly from the LLM provider."""
        start = time.perf_counter()
        cleaned = self._validate_query(query)
        inj = LegalAnswerVerifier.detect_prompt_injection(cleaned)
        analyzed = self._analyzer.analyze(cleaned) if self._analyzer is not None else None
        key = analyzed.canonical_key if analyzed is not None else cleaned
        target = analyzed.expanded_query if analyzed is not None else cleaned

        hit, cache_ms, vec = self._lookup_caches(cleaned, key, target, analyzed, use_cache, start)
        if hit is not None:
            yield from emit_instant_answer_events(hit, verification_status="cached")
            return

        cls_start = time.perf_counter()
        q_class, diff, vec = classify_with_cascade(
            cleaned=cleaned,
            embed_target=target,
            existing_vec=vec,
            classifier=self._classifier,
            embedder=self._embedder,
            jev_classifier=self._jev_classifier,
            jev_escalation_only=self._jev_escalation_only,
        )
        cls_ms = round((time.perf_counter() - cls_start) * 1000.0, 3)
        if q_class == QueryClass.OUT_OF_SCOPE:
            tot = round((time.perf_counter() - start) * 1000.0, 3)
            oos = Answer(
                query=cleaned,
                answer=self._out_of_scope,
                query_class=q_class,
                timings=StageTimings(
                    cache_ms=cache_ms, classify_ms=cls_ms, total_ms=tot, ttft_ms=tot
                ),
            )
            self._emit_telemetry(oos, cache_hit=False)
            yield from emit_instant_answer_events(oos, verification_status="out_of_scope")
            return

        yield from dispatch_tiered_stream(
            cleaned=cleaned,
            query_class=q_class,
            difficulty=diff,
            analyzed=analyzed,
            injection_flag=inj,
            start_total=start,
            cache_ms=cache_ms,
            classify_ms=cls_ms,
            retriever=self._retriever,
            formatter=self._formatter,
            medium_synthesizer=self._medium_synthesizer,
            synthesizer_prompt=self._synthesizer_prompt,
            max_context_tokens=self._max_context_tokens,
            retrieve_medium_fn=lambda q: retrieve_medium_dual_vehicle(
                q, self._retriever, self._pool
            ),
            legal_agent=self._agent,
            on_complete=lambda ans: self._finalize_stream(
                ans, use_cache, key, target, vec, analyzed
            ),
        )

    async def execute_stream_async(
        self,
        query: str,
        *,
        use_cache: bool = True,
    ) -> AsyncIterator[dict[str, object]]:
        """Native async SSE stream with in-process streaming singleflight."""
        start = time.perf_counter()
        cleaned = self._validate_query(query)
        inj = LegalAnswerVerifier.detect_prompt_injection(cleaned)
        analyzed = self._analyzer.analyze(cleaned) if self._analyzer is not None else None
        key = analyzed.canonical_key if analyzed is not None else cleaned
        target = analyzed.expanded_query if analyzed is not None else cleaned

        hit, cache_ms, vec = await asyncio.to_thread(
            self._lookup_caches, cleaned, key, target, analyzed, use_cache, start
        )
        if hit is not None:
            for ev in emit_instant_answer_events(hit, verification_status="cached"):
                yield ev
            return

        async def _leader_stream() -> AsyncIterator[dict[str, object]]:
            cls_start = time.perf_counter()
            q_class, diff, resolved_vec = await asyncio.to_thread(
                classify_with_cascade,
                cleaned=cleaned,
                embed_target=target,
                existing_vec=vec,
                classifier=self._classifier,
                embedder=self._embedder,
                jev_classifier=self._jev_classifier,
                jev_escalation_only=self._jev_escalation_only,
            )
            cls_ms = round((time.perf_counter() - cls_start) * 1000.0, 3)
            if q_class == QueryClass.OUT_OF_SCOPE:
                tot = round((time.perf_counter() - start) * 1000.0, 3)
                oos = Answer(
                    query=cleaned,
                    answer=self._out_of_scope,
                    query_class=q_class,
                    timings=StageTimings(
                        cache_ms=cache_ms, classify_ms=cls_ms, total_ms=tot, ttft_ms=tot
                    ),
                )
                self._emit_telemetry(oos, cache_hit=False)
                for ev in emit_instant_answer_events(oos, verification_status="out_of_scope"):
                    yield ev
                return

            async for ev in dispatch_tiered_stream_async(
                cleaned=cleaned,
                query_class=q_class,
                difficulty=diff,
                analyzed=analyzed,
                injection_flag=inj,
                start_total=start,
                cache_ms=cache_ms,
                classify_ms=cls_ms,
                retriever=self._retriever,
                formatter=self._formatter,
                medium_synthesizer=self._medium_synthesizer,
                synthesizer_prompt=self._synthesizer_prompt,
                max_context_tokens=self._max_context_tokens,
                retrieve_medium_fn=lambda q: retrieve_medium_dual_vehicle(
                    q, self._retriever, self._pool
                ),
                legal_agent=self._agent,
                on_complete=lambda ans: self._finalize_stream(
                    ans, use_cache, key, target, resolved_vec, analyzed
                ),
            ):
                yield ev

        if not use_cache:
            async for ev in _leader_stream():
                yield ev
            return

        def _on_coalesced() -> None:
            fn = getattr(self._telemetry, "record_singleflight_coalesced", None)
            if callable(fn):
                fn()

        async for ev in self._stream_singleflight.subscribe_or_lead(
            key, _leader_stream, on_coalesced=_on_coalesced
        ):
            yield ev

    def _validate_query(self, query: str) -> str:
        cleaned = query.strip()
        if not cleaned or len(cleaned) > self._max_query_length:
            raise ValidationError("Query must be non-empty within permitted length")
        return cleaned

    def _lookup_caches(
        self,
        cleaned: str,
        key: str,
        target: str,
        analyzed: AnalyzedQuery | None,
        use_cache: bool,
        start: float,
    ) -> tuple[Answer | None, float, tuple[float, ...] | None]:
        if not use_cache:
            return None, 0.0, None
        c_start = time.perf_counter()
        vec: tuple[float, ...] | None = None
        cached = self._cache.get(key)
        if cached is None and self._semantic_cache is not None:
            vec = self._embedder.embed_query(target)
            cached = self._semantic_cache.get(vec, analyzed)
        c_ms = round((time.perf_counter() - c_start) * 1000.0, 3)
        if cached is None:
            return None, c_ms, vec
        tot = round((time.perf_counter() - start) * 1000.0, 3)
        hit = replace(
            cached,
            query=cleaned,
            cache_hit=True,
            timings=StageTimings(cache_ms=c_ms, total_ms=tot, ttft_ms=tot),
        )
        self._emit_telemetry(hit, cache_hit=True)
        return hit, c_ms, vec

    def _compute_uncached(
        self,
        cleaned: str,
        key: str,
        target: str,
        analyzed: AnalyzedQuery | None,
        vec: tuple[float, ...] | None,
        cache_ms: float,
        start: float,
        persist: bool,
    ) -> Answer:
        cls_start = time.perf_counter()
        q_class, diff, vec = classify_with_cascade(
            cleaned=cleaned,
            embed_target=target,
            existing_vec=vec,
            classifier=self._classifier,
            embedder=self._embedder,
            jev_classifier=self._jev_classifier,
            jev_escalation_only=self._jev_escalation_only,
        )
        cls_ms = round((time.perf_counter() - cls_start) * 1000.0, 3)
        if q_class == QueryClass.OUT_OF_SCOPE:
            tot = round((time.perf_counter() - start) * 1000.0, 3)
            oos = Answer(
                query=cleaned,
                answer=self._out_of_scope,
                query_class=q_class,
                timings=StageTimings(
                    cache_ms=cache_ms, classify_ms=cls_ms, total_ms=tot, ttft_ms=tot
                ),
            )
            self._emit_telemetry(oos, cache_hit=False)
            return oos

        answer, ret_ms, gen_ms, should_cache = execute_in_scope_tier(
            cleaned=cleaned,
            q_class=q_class,
            diff=diff,
            temporal=analyzed.temporal_marker if analyzed is not None else None,
            retriever=self._retriever,
            formatter=self._formatter,
            medium_synthesizer=self._medium_synthesizer,
            synthesizer_prompt=self._synthesizer_prompt,
            max_context_tokens=self._max_context_tokens,
            agent=self._agent,
            pool=self._pool,
            telemetry=self._telemetry,
        )

        tot = round((time.perf_counter() - start) * 1000.0, 3)
        final = replace(
            answer,
            difficulty=diff,
            timings=StageTimings(cache_ms, cls_ms, ret_ms, gen_ms, tot),
        )
        if persist and should_cache:
            self._store_caches(key, target, vec, analyzed, final)
        self._emit_telemetry(final, cache_hit=False)
        return final

    def _store_caches(
        self,
        key: str,
        target: str,
        vec: tuple[float, ...] | None,
        analyzed: AnalyzedQuery | None,
        answer: Answer,
    ) -> None:
        self._cache.put(key, answer)
        if self._semantic_cache is not None:
            self._semantic_cache.put(
                key, vec or self._embedder.embed_query(target), analyzed, answer
            )

    def _finalize_stream(
        self,
        answer: Answer,
        use_cache: bool,
        key: str,
        target: str,
        vec: tuple[float, ...] | None,
        analyzed: AnalyzedQuery | None,
    ) -> None:
        if use_cache and answer.citations:
            self._store_caches(key, target, vec, analyzed, answer)
        self._emit_telemetry(answer, cache_hit=False)

    def _emit_telemetry(self, answer: Answer, *, cache_hit: bool) -> None:
        if self._telemetry is not None:
            self._telemetry.record_rag_outcome(
                answer.query_class, cache_hit, len(answer.citations), answer.timings
            )
