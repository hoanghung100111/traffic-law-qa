"""Unit tests covering conformal routing, guarded semantic cache, PPR, zero-LLM agent."""

import json
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient

from traffic_law_qa.adapters.cache.tiered_cache_adapter import DistributedGuardedSemanticCache
from traffic_law_qa.adapters.embedding.memoized_embedding_adapter import (
    MemoizedDenseEmbeddingAdapter,
)
from traffic_law_qa.adapters.llm.langgraph_agent_adapter import LangGraphAgentAdapter
from traffic_law_qa.adapters.llm.litellm_generation_adapter import LiteLLMGenerationAdapter
from traffic_law_qa.adapters.search.qdrant_index_writer_adapter import QdrantIndexWriterAdapter
from traffic_law_qa.adapters.search.qdrant_search_adapter import QdrantSearchAdapter
from traffic_law_qa.application.answer_query import AnswerQueryUseCase
from traffic_law_qa.config.loader import SettingsLoader
from traffic_law_qa.domain.agent_workflow import AgentWorkflowRules
from traffic_law_qa.domain.answer_formatter import LegalAnswerFormatter
from traffic_law_qa.domain.conformal_calibrator import SplitConformalCalibrator
from traffic_law_qa.domain.entities import Answer, CorpusChunk, RetrievalResult, RetrievedChunk
from traffic_law_qa.domain.legal_query_analyzer import LegalQueryAnalyzer
from traffic_law_qa.domain.legal_reference_graph import LegalReferenceGraph
from traffic_law_qa.domain.mlops_gate import MlOpsGateThresholds, MlOpsPromotionGate
from traffic_law_qa.domain.personalized_pagerank import PersonalizedPageRank
from traffic_law_qa.domain.query_classifier import QueryClassifier
from traffic_law_qa.domain.semantic_cache import GuardedSemanticCache
from traffic_law_qa.domain.value_objects import (
    LegalSource,
    QueryClass,
    QueryDifficulty,
    SparseQuery,
)
from traffic_law_qa.ports.query_classification_port import QueryClassification


def _build_analyzer() -> LegalQueryAnalyzer:
    return LegalQueryAnalyzer(
        colloquial_expansions={"vượt đèn đỏ": "không chấp hành hiệu lệnh của đèn tín hiệu"},
        vehicle_keywords={"xe_may": ("xe máy", "mô tô"), "oto": ("ô tô", "xe con")},
        vehicle_decree_articles={"xe_may": (7, 14), "oto": (6, 13)},
        intent_keywords={"fine": ("phạt bao nhiêu", "mức phạt"), "point_deduction": ("trừ điểm",)},
    )


def test_semantic_cache_bounds_partitions_and_evicts_least_recently_used() -> None:
    query = _build_analyzer().analyze("xe máy vượt đèn đỏ phạt bao nhiêu")
    cache = GuardedSemanticCache(max_partitions=2)
    answer = Answer(query="q", answer="a", query_class=QueryClass.SIMPLE_LEGAL)
    first = replace(query, temporal_marker="2024")
    second = replace(query, temporal_marker="2025")
    third = replace(query, temporal_marker="2026")
    cache.put("first", (1.0, 0.0), first, answer)
    cache.put("second", (1.0, 0.0), second, answer)
    assert cache.get((1.0, 0.0), first) == answer
    cache.put("third", (1.0, 0.0), third, answer)
    assert cache.get((1.0, 0.0), second) is None
    assert cache.get((1.0, 0.0), first) == answer
    assert cache.get((1.0, 0.0), third) == answer


def test_distributed_semantic_hits_do_not_shift_the_cached_vector() -> None:
    answer = Answer(query="original", answer="a", query_class=QueryClass.SIMPLE_LEGAL)
    entry = GuardedSemanticCache.serialize_entry("original", (1.0, 0.0), answer)

    class RedisStub:
        def lrange(self, key: str, start: int, stop: int) -> list[str]:
            return [json.dumps(entry)]

    cache = DistributedGuardedSemanticCache(redis_client=RedisStub(), similarity_threshold=0.93)
    assert cache.get((0.96, 0.28), None) is not None
    assert cache.get((0.84, 0.54), None) is None


def test_split_conformal_calibrator_fits_quantile_and_flags_uncertainty() -> None:
    calibrator = SplitConformalCalibrator(alpha=0.10)
    q_hat = calibrator.fit([0.92, 0.88, 0.95, 0.85, 0.90, 0.91, 0.87, 0.93, 0.89])
    assert 0.05 <= q_hat <= 0.20

    certain = calibrator.evaluate(
        {"simple_legal": 0.94, "complex_legal": 0.04, "out_of_scope": 0.02}
    )
    assert certain.is_certain is True
    assert certain.prediction_set == ("simple_legal",)

    ambiguous = calibrator.evaluate(
        {"simple_legal": 0.49, "complex_legal": 0.48, "out_of_scope": 0.03}
    )
    assert ambiguous.is_certain is False


def test_query_classifier_prevents_substring_false_positives_on_legal_queries() -> None:
    classifier = QueryClassifier(
        similarity_threshold=0.5,
        prototypes={
            "out_of_scope": ("giá xăng hôm nay",),
            "simple_legal": ("vượt đèn đỏ xe máy phạt bao nhiêu",),
            "complex_legal": ("vừa say rượu vừa vượt đèn đỏ",),
        },
        prototype_embeddings=[(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)],
        keywords={
            "out_of_scope": ("xăng", "thuốc", "sức khỏe"),
            "complex_legal": ("so sánh", "tổng cộng"),
            "simple_legal": ("phạt bao nhiêu",),
        },
    )

    assert (
        classifier.classify_by_keywords("Xe chở xăng chạy quá tốc độ bị phạt bao nhiêu?")
        == QueryClass.SIMPLE_LEGAL
    )
    assert (
        classifier.classify_by_keywords("Tôi vừa vượt đèn đỏ xe máy phạt bao nhiêu?")
        == QueryClass.SIMPLE_LEGAL
    )
    assert (
        classifier.classify_by_keywords("Xe máy vừa vượt đèn đỏ vừa không đội mũ bảo hiểm")
        == QueryClass.COMPLEX_LEGAL
    )
    assert (
        classifier.infer_difficulty(
            "So sánh mức phạt nồng độ cồn giữa xe máy và ô tô",
            QueryClass.COMPLEX_LEGAL,
        )
        == QueryDifficulty.MEDIUM
    )


def test_guarded_semantic_cache_hits_paraphrase_and_blocks_vehicle_collision() -> None:
    analyzer = _build_analyzer()
    sem_cache = GuardedSemanticCache(version="v1", similarity_threshold=0.90)

    moto_q1 = analyzer.analyze("xe máy vượt đèn đỏ phạt bao nhiêu")
    moto_q2 = analyzer.analyze("đi mô tô vượt đèn đỏ mức phạt thế nào")
    car_q = analyzer.analyze("ô tô vượt đèn đỏ phạt bao nhiêu")

    moto_ans = Answer(
        query="xe máy vượt đèn đỏ phạt bao nhiêu",
        answer="Phạt 4–6 triệu đồng",
        query_class=QueryClass.SIMPLE_LEGAL,
        citations=("Điều 7 Khoản 7 — 168/2024/NĐ-CP",),
    )
    sem_cache.put(moto_q1.canonical_key, (0.8, 0.6, 0.0), moto_q1, moto_ans)

    hit = sem_cache.get((0.81, 0.59, 0.0), moto_q2)
    assert hit is not None and hit.answer == "Phạt 4–6 triệu đồng"

    # Identical vector on automobile query MUST NOT collide across vehicle guardrail
    collision = sem_cache.get((0.8, 0.6, 0.0), car_q)
    assert collision is None


def test_personalized_pagerank_propagates_across_multihop_legal_citations() -> None:
    corpus = [
        CorpusChunk(
            chunk_id="luat_d15",
            point_id=1,
            text="Quy tắc chuyển hướng xe.",
            payload={"chunk_id": "luat_d15", "loai_van_ban": "luat", "referenced_dieu": []},
        ),
        CorpusChunk(
            chunk_id="dieu_7_khoan_4",
            point_id=2,
            text="Chuyển hướng không có tín hiệu báo hướng rẽ.",
            payload={
                "chunk_id": "dieu_7_khoan_4",
                "loai_van_ban": "nghi_dinh",
                "dieu_so": 7,
                "khoan_so": 4,
                "muc_phat_tu": 600000,
                "muc_phat_den": 800000,
                "referenced_dieu": ["luat_d15"],
            },
        ),
        CorpusChunk(
            chunk_id="dieu_7_khoan_13",
            point_id=3,
            text="Thực hiện hành vi tại khoản 4 Điều này bị trừ điểm giấy phép lái xe 02 điểm.",
            payload={
                "chunk_id": "dieu_7_khoan_13",
                "loai_van_ban": "nghi_dinh",
                "dieu_so": 7,
                "khoan_so": 13,
                "muc_phat_tu": None,
                "referenced_dieu": [],
            },
        ),
    ]
    graph = LegalReferenceGraph.from_corpus(corpus)
    ppr = PersonalizedPageRank(damping=0.25, iterations=6)
    ranks = ppr.propagate(
        {"dieu_7_khoan_4": 1.0},
        lambda cid: graph.weighted_neighbors(cid, include_point_deduction=True),
    )
    assert ranks["dieu_7_khoan_13"] > ranks["luat_d15"] > 0.0


def test_deterministic_clause_splitter_and_zero_llm_grader_cut_agent_to_one_call() -> None:
    clauses = AgentWorkflowRules.split_compound_query(
        "Xe máy vừa say rượu vừa vượt đèn đỏ vừa không đội mũ phạt tổng cộng bao nhiêu?"
    )
    assert clauses == ["Xe máy say rượu", "Xe máy vượt đèn đỏ", "Xe máy không đội mũ"]

    class CountingModel:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, prompt: str) -> str:
            self.calls += 1
            return "Tổng hợp mức phạt cho cả 3 hành vi theo Điều 7 Nghị định 168/2024/NĐ-CP."

    class StubRetriever:
        def retrieve(
            self,
            query: str,
            top_k: int = 5,
            source: LegalSource | None = None,
        ) -> RetrievalResult:
            chunk = RetrievedChunk(
                chunk_id="dieu_7_khoan_7",
                score=0.88,
                loai_van_ban="nghi_dinh",
                so_hieu="168/2024/NĐ-CP",
                dieu_so=7,
                khoan_so=7,
                muc_phat_tu=4000000,
                muc_phat_den=6000000,
                text="Phạt tiền từ 4 đến 6 triệu đồng.",
            )
            return RetrievalResult(query=query, source=LegalSource.NGHI_DINH, results=(chunk,))

    model = CountingModel()
    agent = LangGraphAgentAdapter(
        text_model=model,
        retriever=StubRetriever(),
        prompts={
            "decomposer": "Decompose",
            "grader": "Grade",
            "rewriter": "Rewrite",
            "synthesizer": "Synthesize",
        },
        insufficient_evidence_answer="Thiếu căn cứ",
        deterministic_decompose=True,
        score_grader_threshold=0.35,
    )
    ans = agent.answer_complex_query(
        "Xe máy vừa say rượu vừa vượt đèn đỏ vừa không đội mũ phạt tổng cộng bao nhiêu?"
    )
    assert model.calls == 1
    assert ans.citations == ("Điều 7 Khoản 7 — 168/2024/NĐ-CP",)


def test_medium_single_pass_synthesis_and_memoized_single_embedding() -> None:
    class CountingEmbedder:
        def __init__(self) -> None:
            self.query_calls = 0

        @property
        def dimension(self) -> int:
            return 3

        def embed_documents(self, texts: Any) -> list[tuple[float, ...]]:
            return [(0.0, 1.0, 0.0) for _ in texts]

        def embed_query(self, query: str) -> tuple[float, ...]:
            self.query_calls += 1
            return (0.0, 0.0, 1.0)

    raw_emb = CountingEmbedder()
    memo_emb = MemoizedDenseEmbeddingAdapter(raw_emb)
    analyzer = _build_analyzer()

    classifier = QueryClassifier(
        similarity_threshold=0.4,
        prototypes={
            "out_of_scope": ("thời tiết",),
            "simple_legal": ("phạt",),
            "complex_legal": ("so sánh",),
        },
        prototype_embeddings=[(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)],
        keywords={"out_of_scope": (), "complex_legal": (), "simple_legal": ()},
    )

    class SingleSynth:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, prompt: str) -> str:
            self.calls += 1
            return "Xe máy phạt 4–6 triệu (Điều 7), ô tô phạt 18–20 triệu (Điều 6)."

    class NeverCalledAgent:
        def answer_complex_query(self, query: str) -> Answer:
            raise AssertionError("Multi-step agent should be bypassed on MEDIUM difficulty")

    class CheckingRetriever:
        def retrieve(
            self,
            query: str,
            top_k: int = 5,
            source: LegalSource | None = None,
        ) -> RetrievalResult:
            analyzed = analyzer.analyze(query)
            memo_emb.embed_query(analyzed.expanded_query)
            c = RetrievedChunk(
                chunk_id="dieu_7_khoan_7",
                score=0.9,
                loai_van_ban="nghi_dinh",
                so_hieu="168/2024/NĐ-CP",
                dieu_so=7,
                khoan_so=7,
                text="Mức phạt",
            )
            return RetrievalResult(query=query, source=LegalSource.NGHI_DINH, results=(c,))

    class CertainJev:
        def classify(self, query: str) -> QueryClassification | None:
            return QueryClassification(QueryClass.COMPLEX_LEGAL, QueryDifficulty.MEDIUM)

    class NullCache:
        def get(self, query: str) -> Answer | None:
            return None

        def put(self, query: str, answer: Answer) -> None:
            return None

    synth = SingleSynth()
    uc = AnswerQueryUseCase(
        cache=NullCache(),
        classifier=classifier,
        dense_embedder=memo_emb,
        retriever=CheckingRetriever(),
        legal_agent=NeverCalledAgent(),
        formatter=LegalAnswerFormatter(no_chunks_message="Trống"),
        out_of_scope_answer="OOS",
        query_analyzer=analyzer,
        jev_classifier=CertainJev(),
        semantic_cache=GuardedSemanticCache(version="v1"),
        medium_synthesizer=synth,
        synthesizer_prompt="So sánh ngắn gọn",
    )
    ans = uc.execute("Mức phạt vượt đèn đỏ theo Nghị định 168")
    assert synth.calls == 1
    # Semantic cache check + retriever share the exact memoized query embedding (1 raw call!)
    assert raw_emb.query_calls == 1
    assert ans.difficulty == QueryDifficulty.MEDIUM


def test_qdrant_dbsf_quantization_alias_stream_and_paired_bootstrap(tmp_path: Any) -> None:
    recorded: dict[str, Any] = {}

    class FakeQdrant:
        def collection_exists(self, name: str) -> bool:
            return False

        def create_collection(self, **kwargs: Any) -> None:
            recorded["create"] = kwargs

        def update_collection_aliases(self, **kwargs: Any) -> None:
            recorded["aliases"] = kwargs

        def query_points(self, **kwargs: Any) -> Any:
            recorded["query"] = kwargs
            return SimpleNamespace(points=[])

    qdrant = FakeQdrant()
    versioned = QdrantIndexWriterAdapter.build_versioned_collection_name(
        "traffic_law_vn",
        "BAAI/bge-m3",
        1024,
        "abcdef1234567890" * 4,
    )
    assert "bge_m3__1024d__abcdef12" in versioned

    writer = QdrantIndexWriterAdapter(qdrant, versioned, quantization="int8")
    writer.create_fresh_collection(1024)
    assert "quantization_config" in recorded["create"]

    writer.switch_alias("traffic_law_vn", target_collection=versioned, previous_collection="old_v0")
    assert len(recorded["aliases"]["change_aliases_operations"]) == 2

    search = QdrantSearchAdapter(
        qdrant,
        versioned,
        fusion_mode="dbsf",
        quantization_rescore=True,
    )
    search.search((0.1, 0.2), SparseQuery(indices=(1,), values=(0.5,)), LegalSource.ALL, top_k=3)
    assert "search_params" in recorded["query"]

    def fake_stream_completion(**kwargs: Any) -> Any:
        assert kwargs["stream"] is True
        return [
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Điều 7 "))]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Khoản 7"))]),
        ]

    gen = LiteLLMGenerationAdapter(
        model="gemini/gemini-2.0-flash-lite",
        timeout_seconds=10.0,
        max_output_tokens=128,
        temperature=0.0,
        num_retries=0,
        completion_fn=fake_stream_completion,
    )
    assert "".join(gen.generate_stream("Hỏi")) == "Điều 7 Khoản 7"

    gate = MlOpsPromotionGate(MlOpsGateThresholds(bootstrap_resamples=200, random_seed=42))
    paired = gate.paired_bootstrap_test(
        candidate_scores=[1.0, 1.0, 0.95, 1.0, 0.95, 1.0, 1.0, 0.95],
        baseline_scores=[0.5, 0.6, 0.5, 0.7, 0.6, 0.5, 0.6, 0.5],
    )
    assert paired.significant_improvement is True
    assert paired.p_value < 0.05

    from pathlib import Path

    from tests.fakes import build_test_container

    root = Path(__file__).resolve().parents[2]
    settings = SettingsLoader(
        root_dir=root,
        env={"CACHE_BACKEND": "memory", "CHAT_DB_PATH": str(tmp_path / "sse.sqlite3")},
    ).load()
    chunk = RetrievedChunk(
        chunk_id="d7_k7",
        score=0.95,
        loai_van_ban="nghi_dinh",
        so_hieu="168/2024/NĐ-CP",
        dieu_so=7,
        khoan_so=7,
        text="Vượt đèn đỏ xe máy.",
    )
    container = build_test_container(settings=settings, chunks=(chunk,))
    with TestClient(container.http_app) as client:
        sse = client.post("/query/stream", json={"query": "vượt đèn đỏ xe máy phạt bao nhiêu"})
        assert sse.status_code == 200
        assert "event: metadata" in sse.text
        assert "event: delta" in sse.text
        assert "event: done" in sse.text
