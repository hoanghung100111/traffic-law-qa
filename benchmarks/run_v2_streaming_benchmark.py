"""Reproducible V2 async SSE concurrency benchmark (20 / 50 / 100 concurrent subscribers)."""

from __future__ import annotations

import asyncio
import json
import platform
import subprocess
import sys
import threading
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
from traffic_law_qa.config.loader import SettingsLoader  # noqa: E402
from traffic_law_qa.domain.answer_formatter import LegalAnswerFormatter  # noqa: E402
from traffic_law_qa.domain.entities import RetrievedChunk  # noqa: E402
from traffic_law_qa.domain.evaluation_scorer import EvaluationScorer  # noqa: E402
from traffic_law_qa.domain.model_registry import resolve_endpoint_spec  # noqa: E402
from traffic_law_qa.domain.query_classifier import QueryClassifier  # noqa: E402
from traffic_law_qa.domain.source_router import SourceRouter  # noqa: E402
from traffic_law_qa.rag_wiring import build_query_analyzer  # noqa: E402


class AsyncSimulatedLLM:
    """Async deterministic LLM mock emitting 6 tokens x 35ms = 210ms decode."""

    def __init__(self, token_delay_sec: float = 0.035) -> None:
        self._delay = token_delay_sec
        self.calls = 0
        self._tokens = (
            "Theo ",
            "Điều 7 Khoản 7 ",
            "Nghị định 168/2024/NĐ-CP, ",
            "xe máy vượt đèn đỏ phạt từ ",
            "4.000.000 đến ",
            "6.000.000 đồng.",
        )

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


async def _run_concurrency_level(
    concurrency: int,
    *,
    singleflight_enabled: bool,
) -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    settings = SettingsLoader(root_dir=root).load()
    analyzer = build_query_analyzer(settings)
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
    llm = AsyncSimulatedLLM(token_delay_sec=0.035)
    agent = LangGraphAgentAdapter(
        text_model=llm,
        retriever=retriever,
        prompts=settings.prompts,
        insufficient_evidence_answer=settings.responses.insufficient_evidence_answer,
        deterministic_decompose=True,
        score_grader_threshold=0.35,
    )
    uc = AnswerQueryUseCase(
        cache=MemoryCacheAdapter(f"v2_{concurrency}_{singleflight_enabled}", 3600, enabled=True),
        classifier=classifier,
        dense_embedder=dense,
        retriever=retriever,
        legal_agent=agent,
        formatter=LegalAnswerFormatter(no_chunks_message=settings.responses.no_chunks_answer),
        out_of_scope_answer=settings.responses.out_of_scope_answer,
        query_analyzer=analyzer,
        medium_synthesizer=llm,
        synthesizer_prompt=settings.prompts["synthesizer"],
        singleflight_enabled=singleflight_enabled,
    )

    query = "so sánh mức phạt vượt đèn đỏ giữa xe máy và xe ô tô"
    threads_before = threading.active_count()
    peak_threads = threads_before

    async def _one_client() -> tuple[float, float]:
        nonlocal peak_threads
        t0 = time.perf_counter()
        ttft_ms: float | None = None
        async for ev in uc.execute_stream_async(query, use_cache=True):
            peak_threads = max(peak_threads, threading.active_count())
            if ev.get("event") == "delta" and ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0
        return (ttft_ms if ttft_ms is not None else total_ms), total_ms

    wall_start = time.perf_counter()
    results = await asyncio.gather(*[_one_client() for _ in range(concurrency)])
    wall_sec = max(1e-6, time.perf_counter() - wall_start)
    uc.close()
    agent.close()

    ttfts = [r[0] for r in results]
    totals = [r[1] for r in results]
    spec = resolve_endpoint_spec("gemini/gemini-2.5-flash-lite")
    total_cost = round(llm.calls * spec.estimate_cost_usd(1800, 350), 6)

    return {
        "concurrency": concurrency,
        "streaming_singleflight": singleflight_enabled,
        "upstream_llm_calls": llm.calls,
        "duplicate_llm_reduction_pct": round((1.0 - llm.calls / concurrency) * 100.0, 2),
        "extra_os_threads_spawned": max(0, peak_threads - threads_before),
        "ttft_p50_ms": EvaluationScorer.percentile(ttfts, 0.50),
        "ttft_p95_ms": EvaluationScorer.percentile(ttfts, 0.95),
        "e2e_p50_ms": EvaluationScorer.percentile(totals, 0.50),
        "e2e_p95_ms": EvaluationScorer.percentile(totals, 0.95),
        "throughput_streams_per_sec": round(concurrency / wall_sec, 2),
        "est_batch_llm_cost_usd": total_cost,
    }


async def main() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    runs: list[dict[str, Any]] = []
    for level in (20, 50, 100):
        runs.append(await _run_concurrency_level(level, singleflight_enabled=False))
        runs.append(await _run_concurrency_level(level, singleflight_enabled=True))
    commit_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    report = {
        "commit_sha": commit_sha,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "provider_mode": "mocked_async_deterministic_210ms_decode",
        },
        "streaming_concurrency_sweep": runs,
    }
    out = root / "benchmarks" / "v2_streaming_concurrency.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(asyncio.run(main()), ensure_ascii=False, indent=2))
