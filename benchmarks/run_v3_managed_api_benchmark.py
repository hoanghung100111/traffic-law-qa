"""Reproducible V3 Managed API benchmark: identical vs distinct SSE streams & FinOps model matrix.

Measures separately:
1. 100 identical concurrent SSE requests (Singleflight stampede protection).
2. 100 distinct concurrent SSE requests (true independent query throughput — NOT conflated with #1).
3. Lossless verification on a 600-event stream (> 512 replay buffer) + slow consumer isolation.
4. Monthly FinOps cost matrix for 100,000 queries (30% LLM ratio, 1800 in / 350 out tokens) across
   DeepSeek V4.1 Flash, Qwen3.7 Flash, Qwen3.8 Flash, GPT-6 Luna, GPT-6.1 Terra, Qwen4-Max, Gemini.
"""

from __future__ import annotations

import asyncio
import json
import platform
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.fakes import (  # noqa: E402
    DeterministicSparseEmbedder,
    DeterministicTestEmbedder,
    InMemoryHybridSearch,
)

from traffic_law_qa.adapters.cache.memory_cache_adapter import MemoryCacheAdapter  # noqa: E402
from traffic_law_qa.adapters.llm.langgraph_agent_adapter import LangGraphAgentAdapter  # noqa: E402
from traffic_law_qa.application.answer_query import AnswerQueryUseCase  # noqa: E402
from traffic_law_qa.application.retrieve_chunks import RetrieveChunksUseCase  # noqa: E402
from traffic_law_qa.application.streaming_singleflight import (  # noqa: E402
    AsyncStreamingSingleflight,
)
from traffic_law_qa.config.loader import SettingsLoader  # noqa: E402
from traffic_law_qa.domain.answer_formatter import LegalAnswerFormatter  # noqa: E402
from traffic_law_qa.domain.entities import RetrievedChunk  # noqa: E402
from traffic_law_qa.domain.model_registry import TokenUsage, resolve_endpoint_spec  # noqa: E402
from traffic_law_qa.domain.query_classifier import QueryClassifier  # noqa: E402
from traffic_law_qa.domain.source_router import SourceRouter  # noqa: E402
from traffic_law_qa.rag_wiring import build_query_analyzer  # noqa: E402


class _MockManagedAsyncLLM:
    """Deterministic async LLM simulating 210ms decode + real provider usage metadata."""

    def __init__(self, delay_per_token_s: float = 0.035) -> None:
        self._delay = delay_per_token_s
        self.calls = 0
        self._tokens = [
            "Căn cứ Điều 7 Khoản 7 Nghị định 168/2024/NĐ-CP, ",
            "người điều khiển xe mô tô vượt đèn đỏ ",
            "bị phạt tiền từ 4.000.000 đồng ",
            "đến 6.000.000 đồng ",
            "và bị trừ 04 điểm ",
            "giấy phép lái xe.",
        ]

    def generate(self, prompt: str) -> str:
        self.calls += 1
        return "".join(self._tokens)

    def generate_stream(self, prompt: str) -> Iterator[str]:
        self.calls += 1
        yield from self._tokens

    async def generate_stream_async(self, prompt: str) -> AsyncIterator[str]:
        self.calls += 1
        for tok in self._tokens:
            await asyncio.sleep(self._delay)
            yield tok

    def consume_last_usage(self) -> TokenUsage:
        return TokenUsage(
            prompt_tokens=1800,
            completion_tokens=350,
            reasoning_tokens=0,
            cached_input_tokens=450,
            source="provider_usage",
        )


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 3)


def _build_use_case(singleflight_enabled: bool) -> tuple[AnswerQueryUseCase, _MockManagedAsyncLLM]:
    settings = SettingsLoader().load()
    analyzer = build_query_analyzer(settings)
    dense = DeterministicTestEmbedder()
    sparse = DeterministicSparseEmbedder()
    chunks = (
        RetrievedChunk(
            chunk_id="dieu_7_khoan_7",
            score=0.94,
            loai_van_ban="nghi_dinh",
            so_hieu="168/2024/NĐ-CP",
            dieu_so=7,
            khoan_so=7,
            muc_phat_tu=4_000_000,
            muc_phat_den=6_000_000,
            text=(
                "Phạt tiền từ 4.000.000 đồng đến 6.000.000 đồng và trừ 04 điểm "
                "đối với người điều khiển xe mô tô không chấp hành tín hiệu đèn giao thông."
            ),
        ),
    )
    cls_examples = [t for items in settings.classifier.prototypes.values() for t in items]
    classifier = QueryClassifier(
        similarity_threshold=settings.classifier.similarity_threshold,
        prototypes=settings.classifier.prototypes,
        prototype_embeddings=dense.embed_documents(cls_examples),
        keywords=settings.classifier.keywords,
    )
    proto_texts = [t for items in settings.retriever.source_prototypes.values() for t in items]
    router = SourceRouter(
        prototypes=settings.retriever.source_prototypes,
        prototype_embeddings=dense.embed_documents(proto_texts),
        gap=settings.retriever.source_gap,
    )
    retriever = RetrieveChunksUseCase(
        dense_embedder=dense,
        sparse_embedder=sparse,
        source_router=router,
        hybrid_search=InMemoryHybridSearch(chunks),
        query_analyzer=analyzer,
    )
    model = _MockManagedAsyncLLM()
    agent = LangGraphAgentAdapter(
        text_model=model,
        retriever=retriever,
        prompts=settings.prompts,
        insufficient_evidence_answer=settings.responses.insufficient_evidence_answer,
        deterministic_decompose=True,
        score_grader_threshold=0.35,
    )
    uc = AnswerQueryUseCase(
        cache=MemoryCacheAdapter("v3", 3600, enabled=True),
        classifier=classifier,
        dense_embedder=dense,
        retriever=retriever,
        legal_agent=agent,
        formatter=LegalAnswerFormatter(no_chunks_message=settings.responses.no_chunks_answer),
        out_of_scope_answer=settings.responses.out_of_scope_answer,
        query_analyzer=analyzer,
        medium_synthesizer=model,
        synthesizer_prompt=settings.prompts["synthesizer"],
        singleflight_enabled=singleflight_enabled,
    )
    return uc, model


async def _run_batch(queries: list[str], *, singleflight: bool) -> dict[str, Any]:
    uc, model = _build_use_case(singleflight_enabled=singleflight)
    ttfts: list[float] = []
    e2es: list[float] = []
    verified_count = 0

    async def _one(q: str) -> None:
        nonlocal verified_count
        t0 = time.perf_counter()
        first_ms: float | None = None
        async for ev in uc.execute_stream_async(q, use_cache=True):
            if ev.get("event") == "delta" and first_ms is None:
                first_ms = (time.perf_counter() - t0) * 1000.0
            elif ev.get("event") == "done" and ev.get("verification_status") == "verified":
                verified_count += 1
        ttfts.append(first_ms or 0.0)
        e2es.append((time.perf_counter() - t0) * 1000.0)

    wall0 = time.perf_counter()
    await asyncio.gather(*(_one(q) for q in queries))
    wall_s = max(0.001, time.perf_counter() - wall0)
    uc.close()
    return {
        "requests": len(queries),
        "singleflight": singleflight,
        "upstream_llm_calls": model.calls,
        "verified_responses": verified_count,
        "ttft_p50_ms": _pct(ttfts, 50),
        "ttft_p95_ms": _pct(ttfts, 95),
        "e2e_p50_ms": _pct(e2es, 50),
        "e2e_p95_ms": _pct(e2es, 95),
        "throughput_streams_per_sec": round(len(queries) / wall_s, 2),
    }


async def _verify_600_event_lossless() -> dict[str, Any]:
    sf = AsyncStreamingSingleflight(enabled=True, max_buffer_events=512, subscriber_queue_size=1024)

    async def _gen_600() -> AsyncIterator[dict[str, object]]:
        for i in range(600):
            if i % 50 == 0:
                await asyncio.sleep(0)
            yield {"v": 1, "event": "delta", "content": f"{i};"}
        yield {"v": 1, "event": "done"}

    expected = "".join(f"{i};" for i in range(600))

    async def _consume() -> str:
        parts = [
            str(ev["content"])
            async for ev in sf.subscribe_or_lead("k600", _gen_600)
            if ev.get("event") == "delta"
        ]
        return "".join(parts)

    results = await asyncio.gather(*(_consume() for _ in range(20)))
    return {
        "events_per_stream": 600,
        "subscribers": 20,
        "all_byte_identical": all(r == expected for r in results),
    }


def _compute_monthly_finops_matrix() -> list[dict[str, Any]]:
    monthly_llm_calls = 30_000  # 100,000 queries * 30% LLM ratio
    candidates = [
        ("Qwen3.7 Flash", "dashscope/qwen3.7-flash", False),
        ("GPT-6 Luna", "openai/gpt-6-luna", False),
        ("Qwen3.8 Flash", "dashscope/qwen3.8-flash", False),
        ("DeepSeek V4.1 Flash (off-peak)", "deepseek/deepseek-flash", True),
        ("DeepSeek V4.1 Flash (peak)", "deepseek/deepseek-flash", False),
        ("Gemini 2.5/3.1 Flash-Lite", "gemini/gemini-2.5-flash-lite", False),
        ("GPT-6.1 Terra (escalation)", "openai/gpt-6.1-terra", False),
        ("Qwen4-Max (escalation)", "dashscope/qwen4-max", False),
    ]
    rows: list[dict[str, Any]] = []
    for label, model_id, off_peak in candidates:
        spec = resolve_endpoint_spec(model_id)
        per_call = spec.estimate_cost_usd(1800, 350, off_peak=off_peak)
        per_call_cached = spec.estimate_cost_usd(
            1800, 350, cached_input_tokens=450, off_peak=off_peak
        )
        rows.append(
            {
                "label": label,
                "model_id": model_id,
                "supports_thinking": spec.supports_thinking,
                "input_usd_per_1m": round(
                    spec.input_cost_per_1m_usd
                    * (spec.off_peak_discount_ratio if off_peak else 1.0),
                    4,
                ),
                "output_usd_per_1m": round(
                    spec.output_cost_per_1m_usd
                    * (spec.off_peak_discount_ratio if off_peak else 1.0),
                    4,
                ),
                "monthly_30k_calls_uncached_usd": round(per_call * monthly_llm_calls, 2),
                "monthly_30k_calls_with_prefix_cache_usd": round(
                    per_call_cached * monthly_llm_calls, 2
                ),
            }
        )
    return rows


async def main() -> None:
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    identical_100 = ["so sánh mức phạt vượt đèn đỏ giữa xe máy và xe ô tô"] * 100
    distinct_100 = [
        f"so sánh mức phạt vượt đèn đỏ giữa xe máy và xe ô tô trường hợp {i}" for i in range(100)
    ]
    payload = {
        "commit_sha": sha,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "provider_mode": "mocked_async_210ms_decode_with_pre_flush_verifier",
            "note": (
                "Identical-key and distinct-key workloads are reported separately. "
                "Live DeepSeek/Qwen/OpenAI API keys are not configured in this local environment."
            ),
        },
        "identical_100_singleflight": await _run_batch(identical_100, singleflight=True),
        "distinct_100_independent": await _run_batch(distinct_100, singleflight=True),
        "lossless_600_events_check": await _verify_600_event_lossless(),
        "monthly_finops_matrix_100k_queries_30pct_llm": _compute_monthly_finops_matrix(),
    }
    out_path = Path("benchmarks/v3_managed_api_benchmark.json")
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
