"""Unit tests covering pure domain entities, classifiers, routers, codecs, scorers."""

import pytest

from traffic_law_qa.domain.agent_workflow import AgentWorkflowRules
from traffic_law_qa.domain.answer_formatter import LegalAnswerFormatter
from traffic_law_qa.domain.corpus_normalizer import CorpusNormalizer
from traffic_law_qa.domain.cursor_codec import CursorCodec
from traffic_law_qa.domain.entities import RetrievedChunk
from traffic_law_qa.domain.evaluation_scorer import EvaluationScorer
from traffic_law_qa.domain.exceptions import EvaluationGateError, ValidationError
from traffic_law_qa.domain.query_classifier import QueryClassifier
from traffic_law_qa.domain.source_router import SourceRouter
from traffic_law_qa.domain.value_objects import EvalCaseSpec, LegalSource, QueryClass


def test_query_classifier_keyword_and_embedding_routing() -> None:
    prototypes = {
        "out_of_scope": ("thời tiết hôm nay",),
        "simple_legal": ("vượt đèn đỏ phạt bao nhiêu",),
        "complex_legal": ("vừa say rượu vừa vượt đèn đỏ",),
    }
    vectors = [
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ]
    classifier = QueryClassifier(
        similarity_threshold=0.6,
        prototypes=prototypes,
        prototype_embeddings=vectors,
        keywords={
            "out_of_scope": ("thời tiết",),
            "complex_legal": ("tổng cộng",),
            "simple_legal": ("phạt bao nhiêu",),
        },
    )

    assert classifier.classify_by_keywords("Thời tiết Hà Nội?") == QueryClass.OUT_OF_SCOPE
    assert (
        classifier.classify_by_keywords("Vượt đèn đỏ bị phạt tổng cộng sao?")
        == QueryClass.COMPLEX_LEGAL
    )
    assert classifier.classify_by_keywords("Xe máy phạt bao nhiêu?") == QueryClass.SIMPLE_LEGAL
    assert classifier.classify_by_keywords("Quy tắc nhường đường nơi giao nhau") is None

    assert (
        classifier.classify_by_embedding((0.1, 0.95, 0.0), "Quy tắc nhường đường")
        == QueryClass.SIMPLE_LEGAL
    )
    assert classifier.classify_by_embedding((0.2, 0.2, 0.2), "Câu mơ hồ") == QueryClass.OUT_OF_SCOPE


def test_source_router_selects_dominant_prototype_or_all() -> None:
    router = SourceRouter(
        prototypes={"nghi_dinh": ("mức phạt",), "luat": ("quy định chung",)},
        prototype_embeddings=[(1.0, 0.0), (0.0, 1.0)],
        gap=0.1,
    )

    assert router.detect((0.95, 0.1)) == LegalSource.NGHI_DINH
    assert router.detect((0.7, 0.68)) == LegalSource.ALL


def test_answer_formatter_builds_citations_and_fines() -> None:
    formatter = LegalAnswerFormatter(no_chunks_message="Không có dữ liệu.")
    empty = formatter.format_direct_answer("câu hỏi", (), QueryClass.SIMPLE_LEGAL)
    assert empty.answer == "Không có dữ liệu."
    assert empty.citations == ()

    chunk = RetrievedChunk(
        chunk_id="nd168_d7_k3",
        score=0.92,
        loai_van_ban="nghi_dinh",
        so_hieu="168/2024/NĐ-CP",
        dieu_so=7,
        khoan_so=3,
        muc_phat_tu=800000,
        muc_phat_den=1000000,
        text="Phạt tiền đối với xe mô tô vượt đèn đỏ.",
    )
    formatted = formatter.format_direct_answer("vượt đèn đỏ", (chunk,), QueryClass.SIMPLE_LEGAL)
    assert formatted.citations == ("Điều 7 Khoản 3 — 168/2024/NĐ-CP",)
    assert "800,000 đến 1,000,000 VND" in formatted.answer


def test_agent_workflow_rules_parse_and_bound_rewrites() -> None:
    questions = AgentWorkflowRules.parse_sub_questions(
        '```json\n{"sub_questions": ["câu 1", "câu 2", "câu 1"]}\n```',
        limit=4,
    )
    assert questions == ["câu 1", "câu 2"]

    grades = AgentWorkflowRules.parse_grades("[true, false]", expected_count=2)
    assert grades == [True, False]

    updated_q, counts = AgentWorkflowRules.record_rewrite(
        ["câu 1", "câu 2"], {}, "câu 1", "câu 1 mới"
    )
    assert updated_q == ["câu 1 mới", "câu 2"]
    assert counts["câu 1 mới"] == 1


def test_cursor_codec_roundtrip_and_tamper_rejection() -> None:
    encoded = CursorCodec.encode("sessions", "2026-11-30T00:00:00+00:00", "a" * 32)
    ts, sid = CursorCodec.decode(encoded, "sessions")
    assert ts == "2026-11-30T00:00:00+00:00"
    assert sid == "a" * 32

    with pytest.raises(ValidationError):
        CursorCodec.decode(encoded, "messages")


def test_corpus_normalizer_validates_and_detects_duplicates() -> None:
    luat_raw = {
        "chunk_id": "luat_1",
        "chunk_level": "dieu",
        "text": "Nội dung ngắn",
        "text_with_context": "Điều 1: Nội dung đầy đủ",
        "metadata": {"so_luat": "36/2024/QH15", "ten_luat": "Luật TTATGTĐB", "dieu_so": 1},
    }
    nd_raw = {
        "id": "nd_1",
        "page_content": "Phạt tiền từ 400.000 đồng",
        "metadata": {
            "loai_van_ban": "nghi_dinh",
            "so_hieu": "168/2024/NĐ-CP",
            "so_dieu": 7,
            "so_khoan": 2,
            "muc_phat_tu": 400000,
            "muc_phat_den": 600000,
        },
    }
    c1 = CorpusNormalizer.normalize_law_record(luat_raw)
    c2 = CorpusNormalizer.normalize_decree_record(nd_raw)
    CorpusNormalizer.validate_chunks([c1, c2])

    with pytest.raises(ValidationError):
        CorpusNormalizer.validate_chunks([c1, c1])


def test_evaluation_scorer_and_regression_gate() -> None:
    spec = EvalCaseSpec(
        case_id="tc_001",
        query="vượt đèn đỏ xe máy bị phạt bao nhiêu",
        expected_path="simple_legal",
        expected_dieu=(7,),
        expected_so_hieu="168/2024/NĐ-CP",
        expected_phat_tu=800000,
        expected_phat_den=1000000,
    )
    outcome = EvaluationScorer.score_case(
        spec=spec,
        actual_path="simple_legal",
        answer="• Điều 7 Khoản 3 — 168/2024/NĐ-CP: phạt từ 800,000 đến 1,000,000 VND",
        citations=("Điều 7 Khoản 3 — 168/2024/NĐ-CP",),
        cache_hit=False,
    )
    assert outcome.score == 1.0

    assert EvaluationScorer.percentile([10.0, 20.0, 30.0, 40.0, 100.0], 0.95) == 100.0

    report = {
        "dataset_sha256": "a" * 64,
        "scorer_version": "heuristic-v1",
        "avg_score": 1.0,
        "total": 2,
        "passed": 2,
        "results": [{"id": "tc_1", "score": 1.0}, {"id": "tc_2", "score": 1.0}],
    }
    EvaluationScorer.verify_gate(report, report, minimum_cases=2, maximum_score_drop=0.05)

    degraded = {
        **report,
        "avg_score": 0.5,
        "results": [{"id": "tc_1", "score": 0.5}, {"id": "tc_2", "score": 0.5}],
    }
    with pytest.raises(EvaluationGateError):
        EvaluationScorer.verify_gate(degraded, report, minimum_cases=2, maximum_score_drop=0.05)
