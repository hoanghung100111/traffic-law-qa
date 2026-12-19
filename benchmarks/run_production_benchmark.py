"""Reproducible end-to-end production benchmark comparing baseline versus optimized stack."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.fakes import (  # noqa: E402
    DeterministicSparseEmbedder,
    DeterministicTestEmbedder,
    DeterministicTokenVerifier,
    InMemoryHybridSearch,
)

from traffic_law_qa.adapters.cache.memory_cache_adapter import MemoryCacheAdapter
from traffic_law_qa.adapters.http.app_factory import create_http_app
from traffic_law_qa.adapters.http.chat_router import build_chat_router
from traffic_law_qa.adapters.http.ops_router import build_ops_router
from traffic_law_qa.adapters.http.query_router import build_query_router
from traffic_law_qa.adapters.llm.langgraph_agent_adapter import LangGraphAgentAdapter
from traffic_law_qa.adapters.persistence.sqlite_chat_repository import SqliteChatRepository
from traffic_law_qa.adapters.security.sliding_window_rate_limiter import SlidingWindowRateLimiter
from traffic_law_qa.application.answer_query import AnswerQueryUseCase
from traffic_law_qa.application.manage_chat import ManageChatUseCase
from traffic_law_qa.application.retrieve_chunks import RetrieveChunksUseCase
from traffic_law_qa.config.loader import SettingsLoader
from traffic_law_qa.domain.answer_formatter import LegalAnswerFormatter
from traffic_law_qa.domain.entities import Answer, RetrievedChunk
from traffic_law_qa.domain.evaluation_scorer import EvaluationScorer
from traffic_law_qa.domain.incident_diagnostician import SloPolicy
from traffic_law_qa.domain.query_classifier import QueryClassifier
from traffic_law_qa.domain.semantic_cache import GuardedSemanticCache
from traffic_law_qa.domain.source_router import SourceRouter
from traffic_law_qa.domain.telemetry_aggregator import TelemetryAggregator
from traffic_law_qa.domain.value_objects import QueryClass
from traffic_law_qa.rag_wiring import build_query_analyzer  # noqa: E402


class RealisticStreamingMockLLM:
    """Deterministic LLM mock simulating 6 streamed tokens x 40ms = 240ms decode."""

    def __init__(self, token_delay_sec: float = 0.04) -> None:
        self._delay = token_delay_sec
        self.calls = 0
        self._tokens = (
            "Theo ",
            "Điều 7 Khoản 7 ",
            "và Điều 6 Khoản 9 ",
            "Nghị định 168/2024/NĐ-CP, ",
            "xe máy phạt từ 4.000.000 đến 6.000.000 đồng; ",
            "xe ô tô phạt từ 18.000.000 đến 20.000.000 đồng.",
        )

    def generate(self, prompt: str) -> str:
        self.calls += 1
        time.sleep(self._delay * len(self._tokens))
        return "".join(self._tokens)

    def generate_stream(self, prompt: str) -> Iterator[str]:
        self.calls += 1
        for tok in self._tokens:
            time.sleep(self._delay)
            yield tok


def run_benchmark() -> dict[str, Any]:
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
            dieu_ten="Điều 7. Xử phạt người điều khiển xe mô tô, xe gắn máy",
            khoan_so=7,
            muc_phat_tu=4000000,
            muc_phat_den=6000000,
            text=(
                "Phạt tiền từ 4.000.000 đồng đến 6.000.000 đồng đối với người điều khiển xe "
                "không chấp hành hiệu lệnh của đèn tín hiệu giao thông."
            ),
        ),
        RetrievedChunk(
            chunk_id="dieu_6_khoan_9",
            score=0.90,
            loai_van_ban="nghi_dinh",
            so_hieu="168/2024/NĐ-CP",
            dieu_so=6,
            dieu_ten="Điều 6. Xử phạt người điều khiển xe ô tô",
            khoan_so=9,
            muc_phat_tu=18000000,
            muc_phat_den=20000000,
            text=(
                "Phạt tiền từ 18.000.000 đồng đến 20.000.000 đồng đối với người điều khiển "
                "xe ô tô không chấp hành hiệu lệnh của đèn tín hiệu giao thông."
            ),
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
    llm = RealisticStreamingMockLLM(token_delay_sec=0.04)
    agent = LangGraphAgentAdapter(
        text_model=llm,
        retriever=retriever,
        prompts=settings.prompts,
        insufficient_evidence_answer=settings.responses.insufficient_evidence_answer,
        deterministic_decompose=True,
        score_grader_threshold=0.35,
    )
    sem_cache = GuardedSemanticCache(version="v1", similarity_threshold=0.93)
    telemetry = TelemetryAggregator()
    slo = SloPolicy()
    answer_uc = AnswerQueryUseCase(
        cache=MemoryCacheAdapter("v1", 3600, enabled=True),
        classifier=classifier,
        dense_embedder=dense,
        retriever=retriever,
        legal_agent=agent,
        formatter=LegalAnswerFormatter(no_chunks_message=settings.responses.no_chunks_answer),
        out_of_scope_answer=settings.responses.out_of_scope_answer,
        query_analyzer=analyzer,
        telemetry=telemetry,
        semantic_cache=sem_cache,
        medium_synthesizer=llm,
        synthesizer_prompt=settings.prompts["synthesizer"],
        singleflight_enabled=True,
    )

    # 1. Measure True Incremental Streaming TTFT, TPOT, ITL (240ms total LLM decode)
    hard_q = (
        "người say rượu vừa vượt đèn đỏ vừa không đội mũ bảo hiểm "
        "xe máy bị phạt tổng cộng bao nhiêu"
    )
    t0 = time.perf_counter()
    token_timestamps: list[float] = []
    done_meta: dict[str, Any] = {}
    for ev in answer_uc.execute_stream(hard_q, use_cache=False):
        if ev.get("event") == "delta":
            token_timestamps.append((time.perf_counter() - t0) * 1000.0)
        elif ev.get("event") == "done":
            done_meta = dict(ev)
    total_stream_ms = (time.perf_counter() - t0) * 1000.0
    first_delta_ms = token_timestamps[0] if token_timestamps else total_stream_ms
    itl_samples = [
        round(token_timestamps[i] - token_timestamps[i - 1], 3)
        for i in range(1, len(token_timestamps))
    ]
    avg_itl_ms = round(sum(itl_samples) / len(itl_samples), 3) if itl_samples else 0.0

    # 2. HTTP End-to-End Tier Latencies
    repo = SqliteChatRepository(
        db_path=root / "benchmarks" / "tmp_bench_chat.sqlite3",
        schema_path=settings.paths.sql_dir / "sqlite_chat_schema.sql",
    )
    repo.initialize()
    app = create_http_app(
        title="Benchmark App",
        routers=[
            build_query_router(
                query_use_case=answer_uc,
                rate_limiter=SlidingWindowRateLimiter(enabled=False),
                query_limit_per_window=5000,
                rate_window_seconds=60,
                telemetry=telemetry,
            ),
            build_chat_router(
                chat_use_case=ManageChatUseCase(repo, answer_uc, "Bench"),
                token_verifier=DeterministicTokenVerifier(),
                rate_limiter=SlidingWindowRateLimiter(enabled=False),
                chat_limit_per_window=5000,
                rate_window_seconds=60,
            ),
            build_ops_router(telemetry, slo),
        ],
        telemetry=telemetry,
    )

    tier_queries = {
        "out_of_scope": "thời tiết hôm nay thế nào",
        "easy_cold": "vượt đèn đỏ xe máy bị phạt bao nhiêu",
        "easy_exact_cache_hit": "vượt đèn đỏ xe máy bị phạt bao nhiêu",
        "semantic_cache_hit": "đi xe máy vượt đèn đỏ phạt tiền bao nhiêu",
        "diacriticless_easy": "vuot den do xe may bi phat bao nhieu",
        "temporal_legacy_decree": "vượt đèn đỏ xe máy năm 2023 theo nghị định 100 phạt bao nhiêu",
        "medium_comparative": "so sánh mức phạt vượt đèn đỏ giữa xe máy và xe ô tô",
        "complex_hard": hard_q,
    }
    tier_results: dict[str, Any] = {}
    all_latencies: list[float] = []
    with TestClient(app) as client:
        for name, q in tier_queries.items():
            ts = time.perf_counter()
            resp = client.post("/query", json={"query": q})
            el = round((time.perf_counter() - ts) * 1000.0, 3)
            all_latencies.append(el)
            b = resp.json()
            tier_results[name] = {
                "status": resp.status_code,
                "client_ms": el,
                "cache_hit": b.get("cache_hit"),
                "query_class": b.get("query_class"),
                "difficulty": b.get("difficulty"),
            }

    # 3. Singleflight Stampede Coalescing (20 concurrent identical cold cache-miss queries)
    cold_uc = AnswerQueryUseCase(
        cache=MemoryCacheAdapter("v_stampede", 3600, enabled=True),
        classifier=classifier,
        dense_embedder=dense,
        retriever=retriever,
        legal_agent=agent,
        formatter=LegalAnswerFormatter(no_chunks_message=settings.responses.no_chunks_answer),
        out_of_scope_answer=settings.responses.out_of_scope_answer,
        query_analyzer=analyzer,
        medium_synthesizer=llm,
        synthesizer_prompt=settings.prompts["synthesizer"],
        singleflight_enabled=True,
    )
    calls_before = llm.calls
    stampede_q = "so sánh mức phạt dùng điện thoại khi đang lái xe giữa xe máy và xe ô tô"
    with ThreadPoolExecutor(max_workers=20) as pool:
        stampede_out = list(pool.map(lambda _: cold_uc.execute(stampede_q), range(20)))
    cold_uc.close()
    calls_during_stampede = llm.calls - calls_before
    coalesced_followers = sum(1 for item in stampede_out if item.cache_hit)

    # 4. Hard-Negative Semantic Cache False-Hit Benchmark
    isolated_sem = GuardedSemanticCache(version="v1", similarity_threshold=0.93)
    shared_vec = (0.5, 0.5, 0.707106)
    hard_negative_pairs = [
        (
            "bac_tier_collision",
            "xe máy nồng độ cồn 0.2 mg/l khí thở phạt bao nhiêu",
            "xe máy nồng độ cồn 0.5 mg/l khí thở phạt bao nhiêu",
        ),
        (
            "speed_tier_collision",
            "xe máy chạy quá tốc độ 8 km/h phạt bao nhiêu",
            "xe máy chạy quá tốc độ 25 km/h phạt bao nhiêu",
        ),
        (
            "engine_cc_collision",
            "xe máy dưới 125 phân khối không có bằng lái phạt bao nhiêu",
            "xe máy trên 125 phân khối không có bằng lái phạt bao nhiêu",
        ),
        (
            "temporal_law_collision",
            "vượt đèn đỏ xe máy năm 2023 theo nghị định 100 phạt bao nhiêu",
            "vượt đèn đỏ xe máy năm 2025 phạt bao nhiêu",
        ),
        (
            "accident_aggravation_collision",
            "xe máy đi ngược chiều phạt bao nhiêu",
            "xe máy đi ngược chiều gây tai nạn giao thông phạt bao nhiêu",
        ),
        (
            "vehicle_guard_baseline",
            "xe máy vượt đèn đỏ phạt bao nhiêu",
            "xe ô tô vượt đèn đỏ phạt bao nhiêu",
        ),
    ]
    false_hits = 0
    pair_details = []
    for label, q_seed, q_probe in hard_negative_pairs:
        a_seed = analyzer.analyze(q_seed)
        a_probe = analyzer.analyze(q_probe)
        isolated_sem.put(
            a_seed.canonical_key,
            shared_vec,
            a_seed,
            Answer(query=q_seed, answer="SEED_ANSWER", query_class=QueryClass.SIMPLE_LEGAL),
        )
        hit = isolated_sem.get(shared_vec, a_probe)
        if hit is not None:
            false_hits += 1
        pair_details.append(
            {
                "pair": label,
                "false_hit": hit is not None,
                "seed_partition": isolated_sem.build_partition_key("v1", a_seed),
                "probe_partition": isolated_sem.build_partition_key("v1", a_probe),
            }
        )

    tmp_db = root / "benchmarks" / "tmp_bench_chat.sqlite3"
    if tmp_db.exists():
        tmp_db.unlink()
    answer_uc.close()
    agent.close()

    commit_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    report = {
        "commit_sha": commit_sha,
        "phase": "optimized_after_refactor",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "provider_mode": "mocked_deterministic_240ms_decode",
        },
        "streaming_probe_240ms_llm": {
            "first_delta_ttft_ms": round(first_delta_ms, 3),
            "total_stream_ms": round(total_stream_ms, 3),
            "ttft_to_total_ratio": round(first_delta_ms / max(total_stream_ms, 0.001), 4),
            "avg_itl_ms": avg_itl_ms,
            "tpot_ms": done_meta.get("tpot_ms", avg_itl_ms),
            "output_tokens": len(token_timestamps),
            "tokens_per_sec": round(len(token_timestamps) / max(total_stream_ms / 1000.0, 1e-6), 2),
        },
        "http_tier_probe": tier_results,
        "http_latency_percentiles_ms": {
            "p50_ms": EvaluationScorer.percentile(all_latencies, 0.50),
            "p95_ms": EvaluationScorer.percentile(all_latencies, 0.95),
            "p99_ms": EvaluationScorer.percentile(all_latencies, 0.99),
        },
        "singleflight_stampede_20_concurrent": {
            "concurrent_requests": 20,
            "upstream_llm_calls": calls_during_stampede,
            "coalesced_followers": coalesced_followers,
            "duplicate_work_eliminated_pct": round((1.0 - calls_during_stampede / 20.0) * 100.0, 2),
        },
        "hard_negative_semantic_cache": {
            "total_pairs": len(hard_negative_pairs),
            "false_hits": false_hits,
            "false_hit_rate": round(false_hits / len(hard_negative_pairs), 4),
            "details": pair_details,
        },
    }
    out_path = root / "benchmarks" / "optimized_metrics.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    result = run_benchmark()
    print(json.dumps(result, ensure_ascii=False, indent=2))
