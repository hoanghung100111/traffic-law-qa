"""Native async SSE orchestrator with pre-flush legal verification & real provider usage."""

import asyncio
import re
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import asdict, replace
from typing import Any

from traffic_law_qa.application.stream_orchestrator import (
    SSE_PROTOCOL_VERSION,
    emit_instant_answer_events,
)
from traffic_law_qa.domain.answer_formatter import LegalAnswerFormatter
from traffic_law_qa.domain.entities import Answer, RetrievedChunk
from traffic_law_qa.domain.exceptions import DependencyUnavailableError
from traffic_law_qa.domain.legal_answer_verifier import (
    LEGACY_TEMPORAL_NOTICE,
    LegalAnswerVerifier,
)
from traffic_law_qa.domain.legal_query_analyzer import AnalyzedQuery
from traffic_law_qa.domain.model_registry import TokenUsage
from traffic_law_qa.domain.value_objects import QueryClass, QueryDifficulty, StageTimings
from traffic_law_qa.ports.llm_port import LegalAgentPort, TextGenerationPort
from traffic_law_qa.ports.search_port import ChunkRetrievalPort

_STATUTORY_CLAIM_RE = re.compile(
    r"(?:\b\d[\d\.,]*\s*(?:đồng|triệu|nghìn|ngàn|điểm)\b|\b(?:điều|khoản)\s+\d+)",
    re.IGNORECASE,
)
_SENTENCE_END_RE = re.compile(r"[.!?\n]\s*$")


async def _aclose_safely(stream: AsyncIterator[str] | None) -> None:
    if stream is not None:
        aclose = getattr(stream, "aclose", None)
        if callable(aclose):
            await aclose()


def _read_provider_usage(source_obj: Any) -> TokenUsage:
    consume = getattr(source_obj, "consume_last_usage", None)
    if callable(consume):
        val = consume()
        if isinstance(val, TokenUsage):
            return val
    inner_model = getattr(source_obj, "_model", None)
    if inner_model is not None:
        consume_inner = getattr(inner_model, "consume_last_usage", None)
        if callable(consume_inner):
            val = consume_inner()
            if isinstance(val, TokenUsage):
                return val
    return TokenUsage(source="unavailable")


async def stream_incremental_tokens_async(
    *,
    cleaned: str,
    query_class: QueryClass,
    difficulty: QueryDifficulty | None,
    citations: tuple[str, ...],
    evidence_chunks: tuple[RetrievedChunk, ...],
    token_stream_factory: Callable[[], AsyncIterator[str]],
    fallback_formatter: Callable[[], Answer],
    on_complete: Callable[[Answer], None],
    start_total: float,
    cache_ms: float,
    classify_ms: float,
    retrieve_ms: float,
    analyzed: AnalyzedQuery | None,
    injection_detected: bool,
    usage_provider: Callable[[], TokenUsage] | None = None,
) -> AsyncIterator[dict[str, object]]:
    """Stream verified async LLM deltas with pre-flush statutory checks & real usage accounting."""
    yield {
        "v": SSE_PROTOCOL_VERSION,
        "event": "metadata",
        "query_class": str(query_class),
        "difficulty": str(difficulty) if difficulty else None,
        "cache_hit": False,
        "citations": list(citations),
    }
    gen_start = time.perf_counter()
    ttft_ms = 0.0
    ttfa_verified_ms = 0.0
    emitted_chunks: list[str] = []
    pending_buf = ""
    delta_count = 0
    emitted_any = False
    active_stream: AsyncIterator[str] | None = None
    temporal = analyzed.temporal_marker if analyzed is not None else None

    def _emit_verified_segment(segment: str) -> dict[str, object]:
        nonlocal ttft_ms, ttfa_verified_ms, emitted_any, delta_count
        now_ms = round((time.perf_counter() - start_total) * 1000.0, 3)
        if not emitted_any:
            ttft_ms = now_ms
            ttfa_verified_ms = now_ms
            emitted_any = True
        elif ttfa_verified_ms == 0.0:
            ttfa_verified_ms = now_ms
        emitted_chunks.append(segment)
        delta_count += 1
        return {"v": SSE_PROTOCOL_VERSION, "event": "delta", "content": segment}

    try:
        active_stream = token_stream_factory()
        async for delta in active_stream:
            if not delta:
                continue
            pending_buf += delta
            has_claim = bool(_STATUTORY_CLAIM_RE.search(pending_buf))
            if not has_claim and not any(ch.isdigit() for ch in pending_buf):
                yield _emit_verified_segment(pending_buf)
                pending_buf = ""
                continue
            if _SENTENCE_END_RE.search(pending_buf):
                seg_report = LegalAnswerVerifier.verify_answer(
                    pending_buf,
                    evidence_chunks,
                    temporal_marker=temporal,
                    prompt_injection_detected=injection_detected,
                )
                if not seg_report.verified:
                    await _aclose_safely(active_stream)
                    active_stream = None
                    if not emitted_any:
                        fallback = fallback_formatter()
                        now_ms = round((time.perf_counter() - start_total) * 1000.0, 3)
                        yield _emit_verified_segment(fallback.answer)
                        usage = (
                            usage_provider()
                            if usage_provider is not None
                            else TokenUsage(source="unavailable")
                        )
                        yield {
                            "v": SSE_PROTOCOL_VERSION,
                            "event": "done",
                            "latency_ms": now_ms,
                            "ttft_ms": ttft_ms,
                            "ttfa_verified_ms": ttfa_verified_ms,
                            "tpot_ms": 0.0,
                            "delta_count": delta_count,
                            "output_tokens": usage.completion_tokens,
                            "usage": asdict(usage),
                            "verification_status": "extractive_fallback",
                            "stage_timings_ms": {
                                "cache_ms": cache_ms,
                                "classify_ms": classify_ms,
                                "retrieve_ms": retrieve_ms,
                                "generate_ms": round((time.perf_counter() - gen_start) * 1000.0, 3),
                                "total_ms": now_ms,
                                "ttft_ms": ttft_ms,
                            },
                        }
                        return
                    yield {
                        "v": SSE_PROTOCOL_VERSION,
                        "event": "error",
                        "code": "unverified_legal_claim_blocked",
                        "recoverable": True,
                        "message": (
                            "Đã chặn câu chứa số liệu/điều khoản chưa được kiểm chứng trong căn cứ."
                        ),
                    }
                    return
                yield _emit_verified_segment(pending_buf)
                pending_buf = ""

        # Flush final remaining buffer after verifying any statutory claims.
        if pending_buf:
            tail_report = LegalAnswerVerifier.verify_answer(
                pending_buf,
                evidence_chunks,
                temporal_marker=temporal,
                prompt_injection_detected=injection_detected,
            )
            if not tail_report.verified:
                if not emitted_any:
                    fallback = fallback_formatter()
                    now_ms = round((time.perf_counter() - start_total) * 1000.0, 3)
                    yield _emit_verified_segment(fallback.answer)
                    usage = (
                        usage_provider()
                        if usage_provider is not None
                        else TokenUsage(source="unavailable")
                    )
                    yield {
                        "v": SSE_PROTOCOL_VERSION,
                        "event": "done",
                        "latency_ms": now_ms,
                        "ttft_ms": ttft_ms,
                        "ttfa_verified_ms": ttfa_verified_ms,
                        "tpot_ms": 0.0,
                        "delta_count": delta_count,
                        "output_tokens": usage.completion_tokens,
                        "usage": asdict(usage),
                        "verification_status": "extractive_fallback",
                        "stage_timings_ms": {
                            "cache_ms": cache_ms,
                            "classify_ms": classify_ms,
                            "retrieve_ms": retrieve_ms,
                            "generate_ms": round((time.perf_counter() - gen_start) * 1000.0, 3),
                            "total_ms": now_ms,
                            "ttft_ms": ttft_ms,
                        },
                    }
                    return
                yield {
                    "v": SSE_PROTOCOL_VERSION,
                    "event": "error",
                    "code": "unverified_legal_claim_blocked",
                    "recoverable": True,
                    "message": (
                        "Đã chặn phần kết luận chứa số liệu/điều khoản chưa có trong căn cứ."
                    ),
                }
                return
            yield _emit_verified_segment(pending_buf)
            pending_buf = ""
    except DependencyUnavailableError:
        await _aclose_safely(active_stream)
        active_stream = None
        if not emitted_any:
            fallback = fallback_formatter()
            now_ms = round((time.perf_counter() - start_total) * 1000.0, 3)
            yield _emit_verified_segment(fallback.answer)
            usage = (
                usage_provider() if usage_provider is not None else TokenUsage(source="unavailable")
            )
            yield {
                "v": SSE_PROTOCOL_VERSION,
                "event": "done",
                "latency_ms": now_ms,
                "ttft_ms": ttft_ms,
                "ttfa_verified_ms": ttfa_verified_ms,
                "tpot_ms": 0.0,
                "delta_count": delta_count,
                "output_tokens": usage.completion_tokens,
                "usage": asdict(usage),
                "verification_status": "extractive_fallback",
                "stage_timings_ms": {
                    "cache_ms": cache_ms,
                    "classify_ms": classify_ms,
                    "retrieve_ms": retrieve_ms,
                    "generate_ms": round((time.perf_counter() - gen_start) * 1000.0, 3),
                    "total_ms": now_ms,
                    "ttft_ms": ttft_ms,
                },
            }
            return
        yield {
            "v": SSE_PROTOCOL_VERSION,
            "event": "error",
            "code": "upstream_stream_interrupted",
            "recoverable": True,
            "message": (
                "Luồng sinh câu trả lời bị gián đoạn; kết quả chưa hoàn chỉnh không được lưu."
            ),
        }
        return
    finally:
        await _aclose_safely(active_stream)

    gen_ms = round((time.perf_counter() - gen_start) * 1000.0, 3)
    assembled = "".join(emitted_chunks).strip()
    report = LegalAnswerVerifier.verify_answer(
        assembled,
        evidence_chunks,
        temporal_marker=temporal,
        prompt_injection_detected=injection_detected,
    )
    if temporal == "legacy_pre_2025" and "01/01/2025" not in assembled:
        yield {"v": SSE_PROTOCOL_VERSION, "event": "delta", "content": LEGACY_TEMPORAL_NOTICE}
        assembled = report.sanitized_answer

    usage = usage_provider() if usage_provider is not None else TokenUsage(source="unavailable")
    real_out_tokens = usage.completion_tokens if usage.source == "provider_usage" else 0
    first_gen_ms = max(0.0, ttft_ms - (cache_ms + classify_ms + retrieve_ms))
    tpot_ms = (
        round(max(0.0, gen_ms - first_gen_ms) / (real_out_tokens - 1), 3)
        if real_out_tokens > 1
        else 0.0
    )
    total_ms = round((time.perf_counter() - start_total) * 1000.0, 3)
    timings = StageTimings(
        cache_ms=cache_ms,
        classify_ms=classify_ms,
        retrieve_ms=retrieve_ms,
        generate_ms=gen_ms,
        total_ms=total_ms,
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        output_tokens=real_out_tokens,
    )
    final_ans = Answer(
        query=cleaned,
        answer=assembled,
        query_class=query_class,
        citations=citations,
        difficulty=difficulty,
        timings=timings,
    )
    if assembled and report.verified:
        on_complete(final_ans)
    yield {
        "v": SSE_PROTOCOL_VERSION,
        "event": "done",
        "latency_ms": total_ms,
        "ttft_ms": ttft_ms,
        "ttfa_verified_ms": ttfa_verified_ms,
        "tpot_ms": tpot_ms,
        "delta_count": delta_count,
        "output_tokens": real_out_tokens,
        "usage": asdict(usage),
        "verification_status": report.status,
        "stage_timings_ms": {k: float(v) for k, v in asdict(timings).items()},
    }


async def dispatch_tiered_stream_async(
    *,
    cleaned: str,
    query_class: QueryClass,
    difficulty: QueryDifficulty | None,
    analyzed: AnalyzedQuery | None,
    injection_flag: bool,
    start_total: float,
    cache_ms: float,
    classify_ms: float,
    retriever: ChunkRetrievalPort,
    formatter: LegalAnswerFormatter,
    medium_synthesizer: TextGenerationPort | None,
    synthesizer_prompt: str,
    max_context_tokens: int,
    retrieve_medium_fn: Callable[[str], dict[str, list[RetrievedChunk]]],
    legal_agent: LegalAgentPort,
    on_complete: Callable[[Answer], None],
) -> AsyncIterator[dict[str, object]]:
    """Route EASY, MEDIUM, HARD in-scope queries natively on asyncio with zero extra threads."""
    yield {"v": SSE_PROTOCOL_VERSION, "event": "progress", "stage": "retrieving"}
    if query_class == QueryClass.SIMPLE_LEGAL:
        ret_start = time.perf_counter()
        retrieved = await asyncio.to_thread(retriever.retrieve, cleaned)
        retrieve_ms = round((time.perf_counter() - ret_start) * 1000.0, 3)
        direct = formatter.format_direct_answer(cleaned, retrieved.results, query_class)
        ver = LegalAnswerVerifier.verify_answer(
            direct.answer,
            retrieved.results,
            temporal_marker=analyzed.temporal_marker if analyzed else None,
        )
        total_ms = round((time.perf_counter() - start_total) * 1000.0, 3)
        final_direct = replace(
            direct,
            answer=ver.sanitized_answer,
            difficulty=difficulty,
            timings=StageTimings(
                cache_ms=cache_ms,
                classify_ms=classify_ms,
                retrieve_ms=retrieve_ms,
                total_ms=total_ms,
                ttft_ms=total_ms,
            ),
        )
        if retrieved.results:
            on_complete(final_direct)
        for ev in emit_instant_answer_events(
            final_direct, verification_status="deterministic_extractive"
        ):
            yield ev
        return

    if difficulty == QueryDifficulty.MEDIUM and medium_synthesizer is not None:
        ret_start = time.perf_counter()
        chunks_map = await asyncio.to_thread(retrieve_medium_fn, cleaned)
        retrieve_ms = round((time.perf_counter() - ret_start) * 1000.0, 3)
        flat = tuple(c for group in chunks_map.values() for c in group)
        if not flat:
            empty = formatter.format_direct_answer(cleaned, (), QueryClass.COMPLEX_LEGAL)
            for ev in emit_instant_answer_events(
                empty, verification_status="abstained_no_evidence"
            ):
                yield ev
            return
        ctx, citations = LegalAnswerVerifier.build_budgeted_synthesis_context(
            chunks_map, difficulty=difficulty, max_input_tokens=max_context_tokens
        )
        prompt = LegalAnswerVerifier.build_prefix_cached_prompt(synthesizer_prompt, ctx, cleaned)
        synth: Any = medium_synthesizer

        def _make_medium_async() -> AsyncIterator[str]:
            async_fn = getattr(synth, "generate_stream_async", None)
            if callable(async_fn):
                res: AsyncIterator[str] = async_fn(prompt)
                return res

            async def _sync_wrap() -> AsyncIterator[str]:
                sync_iter = synth.generate_stream(prompt)
                try:
                    for tok in sync_iter:
                        yield tok
                finally:
                    close_fn = getattr(sync_iter, "close", None)
                    if callable(close_fn):
                        close_fn()

            return _sync_wrap()

        yield {"v": SSE_PROTOCOL_VERSION, "event": "progress", "stage": "synthesizing"}
        async for ev in stream_incremental_tokens_async(
            cleaned=cleaned,
            query_class=QueryClass.COMPLEX_LEGAL,
            difficulty=difficulty,
            citations=citations,
            evidence_chunks=flat,
            token_stream_factory=_make_medium_async,
            fallback_formatter=lambda: formatter.format_direct_answer(
                cleaned, flat, QueryClass.COMPLEX_LEGAL
            ),
            on_complete=on_complete,
            start_total=start_total,
            cache_ms=cache_ms,
            classify_ms=classify_ms,
            retrieve_ms=retrieve_ms,
            analyzed=analyzed,
            injection_detected=injection_flag,
            usage_provider=lambda: _read_provider_usage(synth),
        ):
            yield ev
        return

    ret_start = time.perf_counter()
    try:
        async_agent_fn = getattr(legal_agent, "stream_complex_query_async", None)
        if callable(async_agent_fn):
            citations, evidence_chunks, agent_async_stream = await async_agent_fn(cleaned)
        else:
            citations, evidence_chunks, sync_stream = await asyncio.to_thread(
                legal_agent.stream_complex_query, cleaned
            )

            async def _wrap_agent() -> AsyncIterator[str]:
                try:
                    for tok in sync_stream:
                        yield tok
                finally:
                    close_fn = getattr(sync_stream, "close", None)
                    if callable(close_fn):
                        close_fn()

            agent_async_stream = _wrap_agent()
        retrieve_ms = round((time.perf_counter() - ret_start) * 1000.0, 3)
    except DependencyUnavailableError:
        fallback_ret = await asyncio.to_thread(retriever.retrieve, cleaned)
        fallback_ans = formatter.format_direct_answer(
            cleaned, fallback_ret.results, QueryClass.COMPLEX_LEGAL
        )
        for ev in emit_instant_answer_events(
            fallback_ans, verification_status="extractive_fallback"
        ):
            yield ev
        return

    yield {"v": SSE_PROTOCOL_VERSION, "event": "progress", "stage": "synthesizing"}
    async for ev in stream_incremental_tokens_async(
        cleaned=cleaned,
        query_class=QueryClass.COMPLEX_LEGAL,
        difficulty=difficulty,
        citations=citations,
        evidence_chunks=evidence_chunks,
        token_stream_factory=lambda: agent_async_stream,
        fallback_formatter=lambda: formatter.format_direct_answer(
            cleaned, evidence_chunks, QueryClass.COMPLEX_LEGAL
        ),
        on_complete=on_complete,
        start_total=start_total,
        cache_ms=cache_ms,
        classify_ms=classify_ms,
        retrieve_ms=retrieve_ms,
        analyzed=analyzed,
        injection_detected=injection_flag,
        usage_provider=lambda: _read_provider_usage(legal_agent),
    ):
        yield ev
