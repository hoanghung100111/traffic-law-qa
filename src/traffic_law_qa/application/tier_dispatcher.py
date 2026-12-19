"""Tiered query classification, parallel dual-vehicle retrieval, medium synthesis."""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from traffic_law_qa.domain.answer_formatter import LegalAnswerFormatter
from traffic_law_qa.domain.entities import Answer, RetrievedChunk
from traffic_law_qa.domain.exceptions import DependencyUnavailableError
from traffic_law_qa.domain.legal_answer_verifier import LegalAnswerVerifier
from traffic_law_qa.domain.query_classifier import QueryClassifier
from traffic_law_qa.domain.value_objects import QueryClass, QueryDifficulty
from traffic_law_qa.ports.embedding_port import DenseEmbeddingPort
from traffic_law_qa.ports.llm_port import LegalAgentPort, TextGenerationPort
from traffic_law_qa.ports.query_classification_port import QueryClassificationPort
from traffic_law_qa.ports.search_port import ChunkRetrievalPort


def classify_with_cascade(
    *,
    cleaned: str,
    embed_target: str,
    existing_vec: tuple[float, ...] | None,
    classifier: QueryClassifier,
    embedder: DenseEmbeddingPort,
    jev_classifier: QueryClassificationPort | None,
    jev_escalation_only: bool,
) -> tuple[QueryClass, QueryDifficulty | None, tuple[float, ...] | None]:
    """Classify scope plus difficulty via local conformal margin with optional Jev."""
    if jev_classifier is not None and not jev_escalation_only:
        decision = jev_classifier.classify(cleaned)
        if decision is not None:
            return decision.query_class, decision.difficulty, existing_vec

    by_kw = classifier.classify_by_keywords(cleaned)
    if by_kw is not None:
        diff = classifier.infer_difficulty(cleaned, by_kw) if not jev_classifier else None
        return by_kw, diff, existing_vec

    q_vec = existing_vec or embedder.embed_query(embed_target)
    assessed = classifier.assess(q_vec, cleaned)
    if jev_classifier is not None and jev_escalation_only and not assessed.is_certain:
        escalated = jev_classifier.classify(cleaned)
        if escalated is not None:
            return escalated.query_class, escalated.difficulty, q_vec
    diff_out = assessed.difficulty if jev_classifier is None or jev_escalation_only else None
    return assessed.query_class, diff_out, q_vec


def retrieve_medium_dual_vehicle(
    cleaned: str,
    retriever: ChunkRetrievalPort,
    pool: ThreadPoolExecutor,
) -> dict[str, list[RetrievedChunk]]:
    """Run parallel sub-query retrieval when comparing motorcycle versus car provisions."""
    low = cleaned.lower()
    if not (("xe máy" in low or "mô tô" in low) and "ô tô" in low):
        return {cleaned: list(retriever.retrieve(cleaned, top_k=4).results)}
    sub_queries = [f"{cleaned} đối với xe máy", f"{cleaned} đối với xe ô tô"]
    return dict(
        pool.map(
            lambda sq: (sq, list(retriever.retrieve(sq, top_k=3).results)),
            sub_queries,
        )
    )


def synthesize_medium_verified(
    *,
    cleaned: str,
    chunks_map: dict[str, list[RetrievedChunk]],
    synthesizer: TextGenerationPort,
    synthesizer_prompt: str,
    formatter: LegalAnswerFormatter,
    max_context_tokens: int,
    temporal_marker: str | None,
) -> tuple[Answer, bool]:
    """Execute single-pass grounded medium synthesis followed by deterministic verification."""
    flat = [c for items in chunks_map.values() for c in items]
    if not flat:
        return formatter.format_direct_answer(cleaned, (), QueryClass.COMPLEX_LEGAL), False
    ctx, citations = LegalAnswerVerifier.build_budgeted_synthesis_context(
        chunks_map,
        difficulty=QueryDifficulty.MEDIUM,
        max_input_tokens=max_context_tokens,
    )
    prompt = LegalAnswerVerifier.build_prefix_cached_prompt(
        synthesizer_prompt,
        ctx,
        cleaned,
    )
    text = synthesizer.generate(prompt)
    report = LegalAnswerVerifier.verify_answer(text, flat, temporal_marker=temporal_marker)
    answer = Answer(
        query=cleaned,
        answer=report.sanitized_answer,
        query_class=QueryClass.COMPLEX_LEGAL,
        citations=citations,
    )
    return answer, report.verified


def execute_in_scope_tier(
    *,
    cleaned: str,
    q_class: QueryClass,
    diff: QueryDifficulty | None,
    temporal: str | None,
    retriever: ChunkRetrievalPort,
    formatter: LegalAnswerFormatter,
    medium_synthesizer: TextGenerationPort | None,
    synthesizer_prompt: str,
    max_context_tokens: int,
    agent: LegalAgentPort,
    pool: ThreadPoolExecutor,
    telemetry: object,
) -> tuple[Answer, float, float, bool]:
    """Execute in-scope EASY, MEDIUM, or HARD tier returning (answer, ret_ms, gen_ms, cache_ok)."""
    ret_ms, gen_ms, should_cache = 0.0, 0.0, False
    if q_class == QueryClass.SIMPLE_LEGAL:
        r_s = time.perf_counter()
        ret = retriever.retrieve(cleaned)
        ret_ms = round((time.perf_counter() - r_s) * 1000.0, 3)
        raw = formatter.format_direct_answer(cleaned, ret.results, q_class)
        ver = LegalAnswerVerifier.verify_answer(raw.answer, ret.results, temporal)
        return replace(raw, answer=ver.sanitized_answer), ret_ms, 0.0, bool(ret.results)

    if diff == QueryDifficulty.MEDIUM and medium_synthesizer is not None:
        r_s = time.perf_counter()
        cmap = retrieve_medium_dual_vehicle(cleaned, retriever, pool)
        ret_ms = round((time.perf_counter() - r_s) * 1000.0, 3)
        g_s = time.perf_counter()
        try:
            answer, ok = synthesize_medium_verified(
                cleaned=cleaned,
                chunks_map=cmap,
                synthesizer=medium_synthesizer,
                synthesizer_prompt=synthesizer_prompt,
                formatter=formatter,
                max_context_tokens=max_context_tokens,
                temporal_marker=temporal,
            )
            fn = getattr(telemetry, "record_verification_outcome", None)
            if callable(fn):
                fn(verified=ok)
            gen_ms = round((time.perf_counter() - g_s) * 1000.0, 3)
            return answer, ret_ms, gen_ms, bool(answer.citations) and ok
        except DependencyUnavailableError:
            gen_ms = round((time.perf_counter() - g_s) * 1000.0, 3)
            flat = [c for grp in cmap.values() for c in grp]
            return (
                formatter.format_direct_answer(cleaned, flat, QueryClass.COMPLEX_LEGAL),
                ret_ms,
                gen_ms,
                False,
            )

    g_s = time.perf_counter()
    try:
        answer = agent.answer_complex_query(cleaned)
        gen_ms = round((time.perf_counter() - g_s) * 1000.0, 3)
        if temporal == "legacy_pre_2025" and "01/01/2025" not in answer.answer:
            ver = LegalAnswerVerifier.verify_answer(answer.answer, (), temporal)
            answer = replace(answer, answer=ver.sanitized_answer)
        should_cache = bool(answer.citations)
    except DependencyUnavailableError:
        gen_ms = round((time.perf_counter() - g_s) * 1000.0, 3)
        r_s = time.perf_counter()
        ret = retriever.retrieve(cleaned)
        ret_ms = round((time.perf_counter() - r_s) * 1000.0, 3)
        answer = formatter.format_direct_answer(cleaned, ret.results, QueryClass.COMPLEX_LEGAL)
    return answer, ret_ms, gen_ms, should_cache
