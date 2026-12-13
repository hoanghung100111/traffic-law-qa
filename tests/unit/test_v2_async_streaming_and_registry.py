"""V2 tests for per-model endpoint isolation, async streaming, and streaming singleflight."""

import asyncio
from collections.abc import AsyncIterator, Iterator
from typing import Any
from unittest.mock import MagicMock

from tests.fakes import (
    DeterministicSparseEmbedder,
    DeterministicTestEmbedder,
    InMemoryHybridSearch,
)

from traffic_law_qa.adapters.cache.memory_cache_adapter import MemoryCacheAdapter
from traffic_law_qa.adapters.llm.langgraph_agent_adapter import LangGraphAgentAdapter
from traffic_law_qa.adapters.llm.litellm_generation_adapter import LiteLLMGenerationAdapter
from traffic_law_qa.application.answer_query import AnswerQueryUseCase
from traffic_law_qa.application.retrieve_chunks import RetrieveChunksUseCase
from traffic_law_qa.config.loader import SettingsLoader
from traffic_law_qa.domain.answer_formatter import LegalAnswerFormatter
from traffic_law_qa.domain.entities import RetrievedChunk
from traffic_law_qa.domain.model_registry import is_retired_model, resolve_endpoint_spec
from traffic_law_qa.domain.query_classifier import QueryClassifier
from traffic_law_qa.domain.source_router import SourceRouter
from traffic_law_qa.domain.token_budget import TokenBudgetTracker
from traffic_law_qa.rag_wiring import build_query_analyzer


def test_per_model_endpoint_isolation_prevents_sending_gemini_fallback_to_gpu_api_base() -> None:
    assert is_retired_model("gemini/gemini-2.0-flash-lite") is True
    assert is_retired_model("gemini/gemini-2.5-flash-lite") is False
    assert is_retired_model("gemini/gemini-3.1-flash-lite") is False

    gpu_spec = resolve_endpoint_spec(
        "openai/Qwen/Qwen2.5-14B-Instruct-AWQ",
        api_base="http://gpu-inference.internal:8080/v1",
    )
    gemini_spec = resolve_endpoint_spec(
        "gemini/gemini-2.5-flash-lite",
        api_base="http://gpu-inference.internal:8080/v1",
    )
    assert gpu_spec.api_base == "http://gpu-inference.internal:8080/v1"
    assert gemini_spec.api_base is None

    recorded_calls: list[dict[str, Any]] = []

    def _fake_completion(**kwargs: Any) -> Any:
        recorded_calls.append(dict(kwargs))
        if kwargs["model"].startswith("openai/"):
            raise RuntimeError("GPU host unreachable")
        resp = MagicMock()
        resp.choices = [MagicMock()]
        resp.choices[0].message.content = "Phản hồi từ Gemini cloud fallback"
        return resp

    adapter = LiteLLMGenerationAdapter(
        model="openai/Qwen/Qwen2.5-14B-Instruct-AWQ",
        fallback_model="gemini/gemini-2.5-flash-lite",
        api_base="http://gpu-inference.internal:8080/v1",
        timeout_seconds=10.0,
        max_output_tokens=256,
        temperature=0.0,
        num_retries=0,
        completion_fn=_fake_completion,
    )
    assert adapter.generate("test prompt") == "Phản hồi từ Gemini cloud fallback"
    assert len(recorded_calls) == 2
    assert recorded_calls[0].get("api_base") == "http://gpu-inference.internal:8080/v1"
    assert "api_base" not in recorded_calls[1]


def test_native_async_streaming_singleflight_and_cancellation_isolation() -> None:
    chunks = (
        RetrievedChunk(
            chunk_id="dieu_7_khoan_7",
            score=0.92,
            loai_van_ban="nghi_dinh",
            so_hieu="168/2024/NĐ-CP",
            dieu_so=7,
            khoan_so=7,
            muc_phat_tu=4000000,
            muc_phat_den=6000000,
            text="Phạt tiền từ 4.000.000 đồng đến 6.000.000 đồng đối với xe mô tô vượt đèn đỏ.",
        ),
    )

    class _AsyncTokenModel:
        def __init__(self) -> None:
            self.async_stream_calls = 0
            self.closed_count = 0
            self._tokens = [
                "Theo ",
                "Điều 7 Khoản 7 ",
                "Nghị định 168/2024/NĐ-CP, ",
                "phạt từ 4.000.000 ",
                "đến 6.000.000 đồng.",
            ]

        def generate(self, prompt: str) -> str:
            return "".join(self._tokens)

        def generate_stream(self, prompt: str) -> Iterator[str]:
            yield from self._tokens

        async def generate_stream_async(self, prompt: str) -> AsyncIterator[str]:
            self.async_stream_calls += 1
            try:
                for tok in self._tokens:
                    await asyncio.sleep(0.015)
                    yield tok
            finally:
                self.closed_count += 1

    settings = SettingsLoader().load()
    analyzer = build_query_analyzer(settings)
    dense = DeterministicTestEmbedder()
    sparse = DeterministicSparseEmbedder()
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
    model = _AsyncTokenModel()
    agent = LangGraphAgentAdapter(
        text_model=model,
        retriever=retriever,
        prompts=settings.prompts,
        insufficient_evidence_answer=settings.responses.insufficient_evidence_answer,
        deterministic_decompose=True,
        score_grader_threshold=0.35,
    )
    uc = AnswerQueryUseCase(
        cache=MemoryCacheAdapter("v2", 3600, enabled=True),
        classifier=classifier,
        dense_embedder=dense,
        retriever=retriever,
        legal_agent=agent,
        formatter=LegalAnswerFormatter(no_chunks_message=settings.responses.no_chunks_answer),
        out_of_scope_answer=settings.responses.out_of_scope_answer,
        query_analyzer=analyzer,
        medium_synthesizer=model,
        synthesizer_prompt=settings.prompts["synthesizer"],
        singleflight_enabled=True,
    )

    async def _run_scenario() -> None:
        query = "so sánh mức phạt vượt đèn đỏ giữa xe máy và xe ô tô"

        async def _consume_full() -> tuple[str, bool]:
            parts: list[str] = []
            coalesced = False
            async for ev in uc.execute_stream_async(query, use_cache=True):
                if ev.get("event") == "metadata" and ev.get("coalesced"):
                    coalesced = True
                elif ev.get("event") == "delta":
                    parts.append(str(ev["content"]))
            return "".join(parts), coalesced

        async def _consume_and_cancel_early() -> int:
            seen = 0
            gen = uc.execute_stream_async(query, use_cache=True)
            try:
                async for ev in gen:
                    if ev.get("event") == "delta":
                        seen += 1
                        if seen == 1:
                            break
            finally:
                await gen.aclose()
            return seen

        # 1 early-cancelling follower + 24 full concurrent subscribers on the exact same cold query
        early_task = asyncio.create_task(_consume_and_cancel_early())
        full_tasks = [asyncio.create_task(_consume_full()) for _ in range(24)]
        early_seen = await early_task
        full_results = await asyncio.gather(*full_tasks)

        expected = "".join(model._tokens)
        assert early_seen == 1
        assert model.async_stream_calls == 1
        assert all(text == expected for text, _ in full_results)
        assert sum(1 for _, is_coal in full_results if is_coal) >= 23

        # Warm cache hit path on execute_stream_async
        cached_events = [ev async for ev in uc.execute_stream_async(query, use_cache=True)]
        assert any(ev.get("event") == "metadata" and ev.get("cache_hit") for ev in cached_events)

        # Out-of-scope path on execute_stream_async
        oos_events = [
            ev async for ev in uc.execute_stream_async("thời tiết hà nội hôm nay thế nào")
        ]
        assert any(ev.get("event") == "done" for ev in oos_events)

        # Easy extractive path on execute_stream_async
        easy_events = [
            ev
            async for ev in uc.execute_stream_async(
                "xe máy vượt đèn đỏ phạt bao nhiêu", use_cache=False
            )
        ]
        assert any(ev.get("event") == "done" for ev in easy_events)

        # Hard LangGraph async streaming path
        hard_events = [
            ev
            async for ev in uc.execute_stream_async(
                "nếu vừa vượt đèn đỏ vừa có nồng độ cồn xe máy bị phạt và trừ điểm thế nào",
                use_cache=False,
            )
        ]
        assert any(ev.get("event") == "done" for ev in hard_events)

    asyncio.run(_run_scenario())
    uc.close()
    agent.close()


def test_token_budget_tracker_enforces_per_request_and_tpm_limits() -> None:
    tracker = TokenBudgetTracker(
        max_tokens_per_minute=5_000,
        max_tokens_per_request=3_000,
        window_seconds=60,
    )
    assert tracker.reserve(3_500, now=100.0).allowed is False
    assert tracker.reserve(2_500, now=100.0).allowed is True
    assert tracker.reserve(2_500, now=101.0).allowed is True
    rejected = tracker.reserve(1_000, now=102.0)
    assert rejected.allowed is False
    assert rejected.retry_after_seconds >= 1
    assert tracker.reserve(1_000, now=165.0).allowed is True


def test_litellm_generate_stream_async_fallback_isolation_and_sync_fallback() -> None:
    recorded_async: list[dict[str, Any]] = []

    class _FakeAsyncChunk:
        def __init__(self, text: str) -> None:
            self.choices = [MagicMock(delta=MagicMock(content=text))]

    async def _fake_acompletion(**kwargs: Any) -> Any:
        recorded_async.append(dict(kwargs))
        if kwargs["model"].startswith("openai/"):
            raise RuntimeError("GPU stream timeout")

        async def _stream() -> AsyncIterator[Any]:
            for part in ("Điều 7 ", "phạt 4-6 triệu."):
                await asyncio.sleep(0)
                yield _FakeAsyncChunk(part)

        return _stream()

    adapter = LiteLLMGenerationAdapter(
        model="openai/Qwen/Qwen2.5-14B-Instruct-AWQ",
        fallback_model="gemini/gemini-2.5-flash-lite",
        api_base="http://gpu-inference.internal:8080/v1",
        timeout_seconds=10.0,
        max_output_tokens=256,
        temperature=0.0,
        num_retries=0,
        completion_fn=MagicMock(),
        acompletion_fn=_fake_acompletion,
    )

    async def _collect() -> str:
        return "".join([tok async for tok in adapter.generate_stream_async("prompt")])

    result = asyncio.run(_collect())
    assert result == "Điều 7 phạt 4-6 triệu."
    assert len(recorded_async) == 2
    assert recorded_async[0].get("api_base") == "http://gpu-inference.internal:8080/v1"
    assert "api_base" not in recorded_async[1]

    # When acompletion_fn is None, adapter falls back cleanly to sync generate_stream
    def _sync_stream(**kwargs: Any) -> Any:
        return iter([_FakeAsyncChunk("Sync "), _FakeAsyncChunk("fallback")])

    sync_only = LiteLLMGenerationAdapter(
        model="gemini/gemini-2.5-flash-lite",
        fallback_model=None,
        api_base=None,
        timeout_seconds=10.0,
        max_output_tokens=128,
        temperature=0.0,
        num_retries=0,
        completion_fn=_sync_stream,
        acompletion_fn=None,
    )

    async def _collect_sync() -> str:
        return "".join([tok async for tok in sync_only.generate_stream_async("prompt")])

    assert asyncio.run(_collect_sync()) == "Sync fallback"


def test_query_router_native_async_sse_endpoint_and_all_tiers() -> None:
    from fastapi.testclient import TestClient

    from traffic_law_qa.adapters.http.app_factory import create_http_app
    from traffic_law_qa.adapters.http.query_router import build_query_router
    from traffic_law_qa.application.streaming_singleflight import AsyncStreamingSingleflight
    from traffic_law_qa.domain.entities import Answer
    from traffic_law_qa.domain.value_objects import QueryClass, RateLimitDecision

    class _AllowAllLimiter:
        def allow_request(self, key: str, limit: int, window_seconds: int) -> RateLimitDecision:
            return RateLimitDecision(allowed=True, remaining=limit - 1, retry_after_seconds=0)

    class _StubAsyncQueryUC:
        def execute(self, query: str, use_cache: bool = True) -> Answer:
            return Answer(
                query=query,
                answer="Phạt 4-6 triệu đồng.",
                query_class=QueryClass.TRAFFIC_LAW,
                citations=("NĐ 168/2024 Điều 7",),
            )

        async def execute_stream_async(
            self, query: str, use_cache: bool = True
        ) -> AsyncIterator[dict[str, object]]:
            yield {"v": 1, "event": "progress", "stage": "retrieving"}
            yield {"v": 1, "event": "metadata", "difficulty": "medium", "sources": []}
            yield {"v": 1, "event": "delta", "content": "Phạt 4-6 triệu "}
            yield {"v": 1, "event": "delta", "content": "theo Điều 7."}
            yield {"v": 1, "event": "done", "answer": "Phạt 4-6 triệu theo Điều 7."}

    router = build_query_router(
        query_use_case=_StubAsyncQueryUC(),  # type: ignore[arg-type]
        rate_limiter=_AllowAllLimiter(),
        query_limit_per_window=60,
        rate_window_seconds=60,
    )
    app = create_http_app(title="v2-test", routers=[router])
    with TestClient(app) as client:
        resp = client.post("/query/stream", json={"query": "xe máy vượt đèn đỏ phạt bao nhiêu"})
        assert resp.status_code == 200
        body = resp.text
        assert "event: progress" in body
        assert "event: metadata" in body
        assert "event: delta" in body
        assert "event: done" in body
        assert "Phạt 4-6 triệu theo Điều 7." in body

    # Verify AsyncStreamingSingleflight cancels leader when all subscribers disconnect
    leader_cancelled = False

    async def _test_leader_cancel() -> None:
        nonlocal leader_cancelled
        sf = AsyncStreamingSingleflight(enabled=True)

        async def _slow_stream() -> AsyncIterator[dict[str, object]]:
            nonlocal leader_cancelled
            try:
                yield {"v": 1, "event": "delta", "content": "chunk1"}
                await asyncio.sleep(5.0)
                yield {"v": 1, "event": "delta", "content": "chunk2"}
            except asyncio.CancelledError:
                leader_cancelled = True
                raise

        gen = sf.subscribe_or_lead("cancel-key", _slow_stream)
        first = await gen.__anext__()
        assert first["content"] == "chunk1"
        await gen.aclose()
        await asyncio.sleep(0.02)

    asyncio.run(_test_leader_cancel())
    assert leader_cancelled is True
