"""Incremental SSE stream orchestrator delivering true low-TTFT token deltas."""

import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, replace
from typing import Any

from traffic_law_qa.domain.answer_formatter import LegalAnswerFormatter
from traffic_law_qa.domain.entities import Answer, RetrievedChunk
from traffic_law_qa.domain.exceptions import DependencyUnavailableError
from traffic_law_qa.domain.legal_answer_verifier import (
    LEGACY_TEMPORAL_NOTICE,
    LegalAnswerVerifier,
)
from traffic_law_qa.domain.legal_query_analyzer import AnalyzedQuery
from traffic_law_qa.domain.value_objects import QueryClass, QueryDifficulty, StageTimings
from traffic_law_qa.ports.llm_port import LegalAgentPort, TextGenerationPort
from traffic_law_qa.ports.search_port import ChunkRetrievalPort

SSE_PROTOCOL_VERSION = 1


def close_iterator_safely(stream: Iterator[str] | None) -> None:
    """Close an upstream generator promptly upon client disconnect or cancellation."""
    if stream is not None:
        close_fn = getattr(stream, "close", None)
        if callable(close_fn):
            close_fn()


def emit_instant_answer_events(
    answer: Answer,
    *,
    verification_status: str,
) -> Iterator[dict[str, object]]:
    """Emit immediate metadata, content delta, done events for cache hits or direct answers."""
    ttft = answer.timings.ttft_ms or answer.timings.total_ms
    yield {
        "v": SSE_PROTOCOL_VERSION,
        "event": "metadata",
        "query_class": str(answer.query_class),
        "difficulty": str(answer.difficulty) if answer.difficulty else None,
        "cache_hit": answer.cache_hit,
        "citations": list(answer.citations),
    }
    if answer.answer:
        yield {"v": SSE_PROTOCOL_VERSION, "event": "delta", "content": answer.answer}
    yield {
        "v": SSE_PROTOCOL_VERSION,
        "event": "done",
        "latency_ms": answer.timings.total_ms,
        "ttft_ms": ttft,
        "tpot_ms": 0.0,
        "output_tokens": 1 if answer.answer else 0,
        "verification_status": verification_status,
        "stage_timings_ms": {k: float(v) for k, v in asdict(answer.timings).items()},
    }


def stream_incremental_tokens(
    *,
    cleaned: str,
    query_class: QueryClass,
    difficulty: QueryDifficulty | None,
    citations: tuple[str, ...],
    evidence_chunks: tuple[RetrievedChunk, ...],
    token_stream_factory: Callable[[], Iterator[str]],
    fallback_formatter: Callable[[], Answer],
    on_complete: Callable[[Answer], None],
    start_total: float,
    cache_ms: float,
    classify_ms: float,
    retrieve_ms: float,
    analyzed: AnalyzedQuery | None,
    injection_detected: bool,
) -> Iterator[dict[str, object]]:
    """Stream real upstream LLM deltas without buffering full completions first."""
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
    token_chunks: list[str] = []
    emitted_any = False
    active_stream: Iterator[str] | None = None

    try:
        active_stream = token_stream_factory()
        for delta in active_stream:
            if not delta:
                continue
            if not emitted_any:
                ttft_ms = round((time.perf_counter() - start_total) * 1000.0, 3)
                emitted_any = True
            token_chunks.append(delta)
            yield {"v": SSE_PROTOCOL_VERSION, "event": "delta", "content": delta}
    except DependencyUnavailableError:
        close_iterator_safely(active_stream)
        active_stream = None
        if not emitted_any:
            fallback = fallback_formatter()
            ttft_ms = round((time.perf_counter() - start_total) * 1000.0, 3)
            total_ms = round((time.perf_counter() - start_total) * 1000.0, 3)
            timings = StageTimings(
                cache_ms=cache_ms,
                classify_ms=classify_ms,
                retrieve_ms=retrieve_ms,
                generate_ms=round((time.perf_counter() - gen_start) * 1000.0, 3),
                total_ms=total_ms,
                ttft_ms=ttft_ms,
            )
            yield {"v": SSE_PROTOCOL_VERSION, "event": "delta", "content": fallback.answer}
            yield {
                "v": SSE_PROTOCOL_VERSION,
                "event": "done",
                "latency_ms": total_ms,
                "ttft_ms": ttft_ms,
                "tpot_ms": 0.0,
                "output_tokens": 1,
                "verification_status": "extractive_fallback",
                "stage_timings_ms": {k: float(v) for k, v in asdict(timings).items()},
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
        close_iterator_safely(active_stream)

    gen_ms = round((time.perf_counter() - gen_start) * 1000.0, 3)
    assembled = "".join(token_chunks).strip()
    temporal = analyzed.temporal_marker if analyzed is not None else None
    report = LegalAnswerVerifier.verify_answer(
        assembled,
        evidence_chunks,
        temporal_marker=temporal,
        prompt_injection_detected=injection_detected,
    )
    if temporal == "legacy_pre_2025" and "01/01/2025" not in assembled:
        yield {"v": SSE_PROTOCOL_VERSION, "event": "delta", "content": LEGACY_TEMPORAL_NOTICE}
        assembled = report.sanitized_answer

    out_count = len(token_chunks)
    first_gen_ms = max(0.0, ttft_ms - (cache_ms + classify_ms + retrieve_ms))
    tpot_ms = round(max(0.0, gen_ms - first_gen_ms) / (out_count - 1), 3) if out_count > 1 else 0.0
    total_ms = round((time.perf_counter() - start_total) * 1000.0, 3)
    timings = StageTimings(
        cache_ms=cache_ms,
        classify_ms=classify_ms,
        retrieve_ms=retrieve_ms,
        generate_ms=gen_ms,
        total_ms=total_ms,
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        output_tokens=out_count,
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
        "tpot_ms": tpot_ms,
        "output_tokens": out_count,
        "verification_status": report.status,
        "stage_timings_ms": {k: float(v) for k, v in asdict(timings).items()},
    }


def dispatch_tiered_stream(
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
) -> Iterator[dict[str, object]]:
    """Route EASY, MEDIUM, HARD in-scope queries through true incremental SSE stages."""
    yield {"v": SSE_PROTOCOL_VERSION, "event": "progress", "stage": "retrieving"}
    if query_class == QueryClass.SIMPLE_LEGAL:
        ret_start = time.perf_counter()
        retrieved = retriever.retrieve(cleaned)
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
        yield from emit_instant_answer_events(
            final_direct, verification_status="deterministic_extractive"
        )
        return

    if difficulty == QueryDifficulty.MEDIUM and medium_synthesizer is not None:
        ret_start = time.perf_counter()
        chunks_map = retrieve_medium_fn(cleaned)
        retrieve_ms = round((time.perf_counter() - ret_start) * 1000.0, 3)
        flat = tuple(c for group in chunks_map.values() for c in group)
        if not flat:
            empty = formatter.format_direct_answer(cleaned, (), QueryClass.COMPLEX_LEGAL)
            yield from emit_instant_answer_events(
                empty, verification_status="abstained_no_evidence"
            )
            return
        ctx, citations = LegalAnswerVerifier.build_budgeted_synthesis_context(
            chunks_map, difficulty=difficulty, max_input_tokens=max_context_tokens
        )
        prompt = LegalAnswerVerifier.build_prefix_cached_prompt(synthesizer_prompt, ctx, cleaned)
        synth: Any = medium_synthesizer
        yield {"v": SSE_PROTOCOL_VERSION, "event": "progress", "stage": "synthesizing"}
        yield from stream_incremental_tokens(
            cleaned=cleaned,
            query_class=QueryClass.COMPLEX_LEGAL,
            difficulty=difficulty,
            citations=citations,
            evidence_chunks=flat,
            token_stream_factory=lambda: synth.generate_stream(prompt),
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
        )
        return

    ret_start = time.perf_counter()
    try:
        citations, evidence_chunks, agent_stream = legal_agent.stream_complex_query(cleaned)
        retrieve_ms = round((time.perf_counter() - ret_start) * 1000.0, 3)
    except DependencyUnavailableError:
        fallback_ret = retriever.retrieve(cleaned)
        fallback_ans = formatter.format_direct_answer(
            cleaned, fallback_ret.results, QueryClass.COMPLEX_LEGAL
        )
        yield from emit_instant_answer_events(
            fallback_ans, verification_status="extractive_fallback"
        )
        return

    yield {"v": SSE_PROTOCOL_VERSION, "event": "progress", "stage": "synthesizing"}
    yield from stream_incremental_tokens(
        cleaned=cleaned,
        query_class=QueryClass.COMPLEX_LEGAL,
        difficulty=difficulty,
        citations=citations,
        evidence_chunks=evidence_chunks,
        token_stream_factory=lambda: agent_stream,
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
    )
