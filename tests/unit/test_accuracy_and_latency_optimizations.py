"""Unit tests verifying IR metrics, query analysis, structural boost, graph, gated rerank."""

import math
from typing import Any

from traffic_law_qa.adapters.llm.langgraph_agent_adapter import LangGraphAgentAdapter
from traffic_law_qa.adapters.reranker.gated_reranker_adapter import GatedRerankerAdapter
from traffic_law_qa.domain.entities import CorpusChunk, RetrievalResult, RetrievedChunk
from traffic_law_qa.domain.evaluation_scorer import EvaluationScorer
from traffic_law_qa.domain.legal_query_analyzer import LegalQueryAnalyzer
from traffic_law_qa.domain.legal_reference_graph import LegalReferenceGraph
from traffic_law_qa.domain.structural_booster import BoostWeights, StructuralBooster
from traffic_law_qa.domain.value_objects import LegalSource


def test_ir_metrics_hit_recall_mrr_ndcg() -> None:
    retrieved = ("c_wrong", "c_gold_1", "c_other", "c_gold_2", "c_tail")
    gold = ("c_gold_1", "c_gold_2")

    metrics = EvaluationScorer.compute_retrieval_metrics(retrieved, gold, k=5)
    assert metrics.hit_at_1 == 0.0
    assert metrics.recall_at_k == 1.0
    assert metrics.mrr_at_k == 0.5
    expected_dcg = (1.0 / math.log2(3)) + (1.0 / math.log2(5))
    expected_idcg = (1.0 / math.log2(2)) + (1.0 / math.log2(3))
    assert math.isclose(metrics.ndcg_at_k, expected_dcg / expected_idcg, rel_tol=1e-5)


def test_legal_query_analyzer_expands_slang_extracts_citations_and_normalizes_cache_key() -> None:
    analyzer = LegalQueryAnalyzer(
        colloquial_expansions={
            "vượt đèn đỏ": "không chấp hành hiệu lệnh của đèn tín hiệu giao thông",
            "bằng lái": "giấy phép lái xe",
        },
        vehicle_keywords={"xe_may": ("xe máy", "mô tô"), "oto": ("ô tô", "xe con")},
        vehicle_decree_articles={"xe_may": (7, 14), "oto": (6, 13)},
        intent_keywords={
            "fine": ("phạt bao nhiêu", "mức phạt"),
            "point_deduction": ("trừ mấy điểm", "trừ điểm"),
        },
    )

    analyzed = analyzer.analyze(
        "Điều 7 Khoản 7: Xe máy vượt đèn đỏ phạt bao nhiêu và trừ mấy điểm bằng lái?"
    )
    assert analyzed.vehicle_type == "xe_may"
    assert analyzed.explicit_dieu == 7
    assert analyzed.explicit_khoan == 7
    assert analyzed.asks_fine is True
    assert analyzed.asks_point_deduction is True
    assert "hiệu lệnh của đèn tín hiệu" in analyzed.expanded_query
    assert "giấy phép lái xe" in analyzed.expanded_query

    k1 = analyzer.canonical_cache_key("  Xe máy VƯỢT ĐÈN ĐỎ phạt bao nhiêu?! ")
    k2 = analyzer.canonical_cache_key("xe máy vượt đèn đỏ phạt bao nhiêu")
    assert k1 == k2


def test_structural_booster_separates_motorcycle_from_car_articles() -> None:
    analyzer = LegalQueryAnalyzer(
        colloquial_expansions={"vượt đèn đỏ": "hiệu lệnh của đèn tín hiệu"},
        vehicle_keywords={"xe_may": ("xe máy",), "oto": ("ô tô",)},
        vehicle_decree_articles={"xe_may": (7, 14), "oto": (6, 13)},
        intent_keywords={"fine": ("phạt bao nhiêu",), "point_deduction": ("trừ điểm",)},
    )
    booster = StructuralBooster(
        vehicle_decree_articles={"xe_may": (7, 14), "oto": (6, 13)},
        weights=BoostWeights(
            explicit_dieu_boost=0.35,
            explicit_khoan_boost=0.20,
            vehicle_match_boost=0.25,
            vehicle_mismatch_penalty=0.30,
            fine_field_boost=0.10,
            lexical_overlap_weight=0.15,
        ),
    )

    car_chunk = RetrievedChunk(
        chunk_id="dieu_6_khoan_9",
        score=0.85,
        loai_van_ban="nghi_dinh",
        so_hieu="168/2024/NĐ-CP",
        dieu_so=6,
        khoan_so=9,
        muc_phat_tu=18000000,
        muc_phat_den=20000000,
        text="Không chấp hành hiệu lệnh của đèn tín hiệu giao thông đối với xe ô tô.",
    )
    moto_chunk = RetrievedChunk(
        chunk_id="dieu_7_khoan_7",
        score=0.80,
        loai_van_ban="nghi_dinh",
        so_hieu="168/2024/NĐ-CP",
        dieu_so=7,
        khoan_so=7,
        muc_phat_tu=4000000,
        muc_phat_den=6000000,
        text="Không chấp hành hiệu lệnh của đèn tín hiệu giao thông đối với xe mô tô.",
    )

    analyzed = analyzer.analyze("vượt đèn đỏ xe máy phạt bao nhiêu")
    reranked = booster.rerank_by_structure(analyzed, [car_chunk, moto_chunk])
    assert reranked[0].chunk_id == "dieu_7_khoan_7"


def test_legal_reference_graph_links_point_deduction_and_split_siblings() -> None:
    chunks = [
        CorpusChunk(
            chunk_id="dieu_7_khoan_7",
            point_id=1,
            text="Phạt tiền từ 4.000.000 đến 6.000.000 đồng khi không chấp hành đèn tín hiệu.",
            payload={
                "chunk_id": "dieu_7_khoan_7",
                "loai_van_ban": "nghi_dinh",
                "so_hieu": "168/2024/NĐ-CP",
                "dieu_so": 7,
                "khoan_so": 7,
                "muc_phat_tu": 4000000,
                "muc_phat_den": 6000000,
                "referenced_dieu": [],
            },
        ),
        CorpusChunk(
            chunk_id="dieu_7_khoan_13",
            point_id=2,
            text=(
                "Ngoài việc bị áp dụng hình thức xử phạt, thực hiện hành vi tại "
                "điểm b khoản 7 Điều này bị trừ điểm giấy phép lái xe 04 điểm."
            ),
            payload={
                "chunk_id": "dieu_7_khoan_13",
                "loai_van_ban": "nghi_dinh",
                "so_hieu": "168/2024/NĐ-CP",
                "dieu_so": 7,
                "khoan_so": 13,
                "muc_phat_tu": None,
                "muc_phat_den": None,
                "referenced_dieu": ["dieu_7_khoan_5"],
            },
        ),
        CorpusChunk(
            chunk_id="dieu_32_khoan_19_p1",
            point_id=3,
            text="Phần 1",
            payload={
                "chunk_id": "dieu_32_khoan_19_p1",
                "loai_van_ban": "nghi_dinh",
                "so_hieu": "168/2024/NĐ-CP",
                "dieu_so": 32,
                "khoan_so": 19,
                "referenced_dieu": [],
            },
        ),
        CorpusChunk(
            chunk_id="dieu_32_khoan_19_p2",
            point_id=4,
            text="Phần 2",
            payload={
                "chunk_id": "dieu_32_khoan_19_p2",
                "loai_van_ban": "nghi_dinh",
                "so_hieu": "168/2024/NĐ-CP",
                "dieu_so": 32,
                "khoan_so": 19,
                "referenced_dieu": [],
            },
        ),
    ]
    graph = LegalReferenceGraph.from_corpus(chunks)
    point_links = graph.related_chunk_ids("dieu_7_khoan_7", include_point_deduction=True)
    assert "dieu_7_khoan_13" in point_links

    siblings = graph.related_chunk_ids("dieu_32_khoan_19_p1", include_split_siblings=True)
    assert "dieu_32_khoan_19_p2" in siblings


def test_gated_reranker_skips_clear_winner_and_reranks_ambiguous() -> None:
    class CountingInnerReranker:
        def __init__(self) -> None:
            self.calls = 0

        def rerank(self, query: str, chunks: Any) -> list[RetrievedChunk]:
            self.calls += 1
            return list(reversed(chunks))

    inner = CountingInnerReranker()
    gated = GatedRerankerAdapter(inner=inner, fast_exit_enabled=True, fast_exit_margin=0.25)

    clear = [
        RetrievedChunk(chunk_id="c1", score=0.95, text="A"),
        RetrievedChunk(chunk_id="c2", score=0.50, text="B"),
    ]
    out_clear = gated.rerank("query", clear)
    assert out_clear[0].chunk_id == "c1"
    assert inner.calls == 0

    close = [
        RetrievedChunk(chunk_id="c1", score=0.72, text="A"),
        RetrievedChunk(chunk_id="c2", score=0.70, text="B"),
    ]
    out_close = gated.rerank("query", close)
    assert out_close[0].chunk_id == "c2"
    assert inner.calls == 1


def test_parallel_batched_langgraph_agent_minimizes_llm_calls() -> None:
    class CountingBatchModel:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, prompt: str) -> str:
            self.calls += 1
            if "sub_questions" in prompt:
                return (
                    '{"sub_questions": ["vượt đèn đỏ xe máy", '
                    '"không đội mũ xe máy", "say rượu xe máy"]}'
                )
            if "JSON object" in prompt and "boolean" in prompt:
                return '{"0": [true], "1": [true], "2": [true]}'
            return "Tổng hợp mức phạt cho cả 3 lỗi theo Điều 7 Nghị định 168/2024/NĐ-CP."

    class FastRetriever:
        def retrieve(
            self,
            query: str,
            top_k: int = 5,
            source: LegalSource | None = None,
        ) -> RetrievalResult:
            chunk = RetrievedChunk(
                chunk_id="dieu_7_khoan_7",
                score=0.9,
                loai_van_ban="nghi_dinh",
                so_hieu="168/2024/NĐ-CP",
                dieu_so=7,
                khoan_so=7,
                muc_phat_tu=4000000,
                muc_phat_den=6000000,
                text="Mức phạt xe mô tô.",
            )
            return RetrievalResult(query=query, source=LegalSource.NGHI_DINH, results=(chunk,))

    llm = CountingBatchModel()
    agent = LangGraphAgentAdapter(
        text_model=llm,
        retriever=FastRetriever(),
        prompts={
            "decomposer": "Phân rã sub_questions",
            "grader": "Grade đơn",
            "rewriter": "Rewrite đơn",
            "synthesizer": "Tổng hợp",
            "batch_grader": "Trả JSON object ánh xạ sang mảng boolean",
            "batch_rewriter": "Trả JSON object câu hỏi mới",
        },
        insufficient_evidence_answer="Thiếu căn cứ",
        max_sub_questions=4,
        max_rewrites=2,
        top_k_per_question=1,
    )
    ans = agent.answer_complex_query(
        "xe máy vừa say rượu vừa vượt đèn đỏ vừa không mũ phạt tổng cộng sao"
    )
    assert llm.calls <= 3
    assert "168/2024/NĐ-CP" in ans.citations[0]


def test_fastembed_dense_and_corpus_lookup_adapters() -> None:
    import numpy as np

    from traffic_law_qa.adapters.embedding.fastembed_dense_adapter import FastEmbedDenseAdapter
    from traffic_law_qa.adapters.search.corpus_chunk_lookup_adapter import (
        InMemoryCorpusLookupAdapter,
    )

    class FakeOnnxEmbedder:
        def embed(self, texts: list[str]) -> list[Any]:
            return [np.array([0.6, 0.8], dtype=np.float32) for _ in texts]

    dense = FastEmbedDenseAdapter(model=FakeOnnxEmbedder(), dimension=2)
    assert dense.dimension == 2
    assert len(dense.embed_query("vượt đèn đỏ")) == 2

    lookup = InMemoryCorpusLookupAdapter(
        [
            CorpusChunk(
                chunk_id="dieu_7_khoan_13",
                point_id=99,
                text="Trừ 04 điểm GPLX",
                payload={"chunk_id": "dieu_7_khoan_13", "loai_van_ban": "nghi_dinh", "dieu_so": 7},
            )
        ]
    )
    found = lookup.get_by_chunk_ids(["dieu_7_khoan_13", "missing"])
    assert len(found) == 1 and found[0].chunk_id == "dieu_7_khoan_13"


def test_full_ablation_and_graph_enriched_retrieval_pipeline() -> None:
    from pathlib import Path

    from tests.fakes import DeterministicSparseEmbedder, DeterministicTestEmbedder

    from traffic_law_qa.ablation_runner import run_ablation_benchmark
    from traffic_law_qa.config.loader import SettingsLoader

    root = Path(__file__).resolve().parents[2]
    settings = SettingsLoader(root_dir=root, env={}).load()
    sample_corpus = [
        CorpusChunk(
            chunk_id="dieu_7_khoan_7",
            point_id=101,
            text="Phạt tiền từ 4.000.000 đến 6.000.000 đồng khi không chấp hành đèn tín hiệu.",
            payload={
                "chunk_id": "dieu_7_khoan_7",
                "loai_van_ban": "nghi_dinh",
                "so_hieu": "168/2024/NĐ-CP",
                "dieu_so": 7,
                "khoan_so": 7,
                "muc_phat_tu": 4000000,
                "muc_phat_den": 6000000,
                "referenced_dieu": [],
            },
        ),
        CorpusChunk(
            chunk_id="dieu_7_khoan_13",
            point_id=102,
            text="Thực hiện hành vi tại khoản 7 Điều này bị trừ điểm giấy phép lái xe 04 điểm.",
            payload={
                "chunk_id": "dieu_7_khoan_13",
                "loai_van_ban": "nghi_dinh",
                "so_hieu": "168/2024/NĐ-CP",
                "dieu_so": 7,
                "khoan_so": 13,
                "muc_phat_tu": None,
                "muc_phat_den": None,
                "referenced_dieu": [],
            },
        ),
        CorpusChunk(
            chunk_id="36/2024/QH15_cIV_d59",
            point_id=103,
            text="Điều 59 quy định độ tuổi của người lái xe.",
            payload={
                "chunk_id": "36/2024/QH15_cIV_d59",
                "loai_van_ban": "luat",
                "so_hieu": "36/2024/QH15",
                "dieu_so": 59,
                "khoan_so": None,
                "muc_phat_tu": None,
                "muc_phat_den": None,
                "referenced_dieu": [],
            },
        ),
    ]
    report = run_ablation_benchmark(
        settings=settings,
        simulated_llm_rtt_seconds=0.0,
        dense_override=DeterministicTestEmbedder(),
        sparse_override=DeterministicSparseEmbedder(),
        corpus_override=sample_corpus,
    )
    assert "3_plus_reference_graph" in report["retrieval_ablation"]
    agent_ablation = report["agent_latency_ablation"]
    assert agent_ablation["parallel_batched_agent"]["llm_calls"] <= 5
    assert (
        agent_ablation["parallel_batched_agent"]["llm_calls"]
        < agent_ablation["sequential_agent"]["llm_calls"]
    )
