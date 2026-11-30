"""Unit tests verifying DataOps validation, MLOps bootstrap gate, SRE burn-rate AIOps."""

import pytest

from traffic_law_qa.domain.corpus_normalizer import CorpusNormalizer
from traffic_law_qa.domain.data_quality_auditor import DataOpsBounds, DataQualityAuditor
from traffic_law_qa.domain.entities import CorpusChunk
from traffic_law_qa.domain.exceptions import EvaluationGateError, ValidationError
from traffic_law_qa.domain.incident_diagnostician import IncidentDiagnostician, SloPolicy
from traffic_law_qa.domain.mlops_gate import MlOpsGateThresholds, MlOpsPromotionGate
from traffic_law_qa.domain.telemetry_aggregator import TelemetryAggregator
from traffic_law_qa.domain.value_objects import QueryClass, StageTimings


def test_dataops_ocr_sanitization_and_corpus_audit() -> None:
    repaired = CorpusNormalizer.sanitize_ocr_text(
        "Người lái xe có nồng độ còn chạy quá 20 km/⁄h bị xử phạt bô sung.",
        {
            "nồng độ còn": "nồng độ cồn",
            "km/⁄h": "km/h",
            "xử phạt bô sung": "xử phạt bổ sung",
        },
    )
    assert "nồng độ cồn" in repaired
    assert "20 km/h" in repaired
    assert "xử phạt bổ sung" in repaired

    chunks = [
        CorpusChunk(
            chunk_id="luat_1",
            point_id=1,
            text="Điều 1 quy định về phạm vi điều chỉnh của Luật trật tự an toàn giao thông.",
            payload={"chunk_id": "luat_1", "loai_van_ban": "luat", "referenced_dieu": []},
        ),
        CorpusChunk(
            chunk_id="dieu_7_khoan_7",
            point_id=2,
            text="Phạt tiền từ 4.000.000 đồng đến 6.000.000 đồng khi vượt đèn đỏ.",
            payload={
                "chunk_id": "dieu_7_khoan_7",
                "loai_van_ban": "nghi_dinh",
                "muc_phat_tu": 4000000,
                "muc_phat_den": 6000000,
                "referenced_dieu": ["luat_1", "missing_ref"],
            },
        ),
    ]
    auditor = DataQualityAuditor(
        DataOpsBounds(
            min_law_chunks=1,
            min_decree_chunks=1,
            min_decree_fine_coverage_ratio=0.5,
            max_unresolved_reference_ratio=0.6,
            min_chunk_chars=20,
            max_chunk_chars=5000,
        )
    )
    report = auditor.audit(chunks)
    assert report.passed is True
    assert report.law_chunks == 1
    assert report.decree_chunks == 1
    assert report.unresolved_references == 1

    strict_auditor = DataQualityAuditor(
        DataOpsBounds(
            min_law_chunks=5,
            min_decree_chunks=1,
            min_decree_fine_coverage_ratio=0.5,
            max_unresolved_reference_ratio=0.0,
            min_chunk_chars=20,
            max_chunk_chars=5000,
        )
    )
    with pytest.raises(ValidationError):
        strict_auditor.enforce(chunks)


def test_mlops_promotion_gate_with_bootstrap_confidence_intervals() -> None:
    gate = MlOpsPromotionGate(
        MlOpsGateThresholds(
            min_recall_at_5=0.80,
            min_mrr_at_5=0.60,
            min_ndcg_at_5=0.65,
            min_grounding_score=0.85,
            max_retrieval_p95_ms=300.0,
            bootstrap_resamples=100,
            random_seed=42,
        )
    )
    passing_metrics = {
        "recall_at_5": 0.8864,
        "mrr_at_5": 0.6985,
        "ndcg_at_5": 0.7301,
        "grounding_score": 0.9545,
        "retrieval_p95_ms": 102.82,
    }
    case_scores = [1.0, 1.0, 0.95, 0.9, 1.0, 0.95, 1.0, 0.9]
    decision = gate.evaluate(
        stage_metrics=passing_metrics,
        case_scores=case_scores,
        corpus_sha256="a" * 64,
        config_sha256="b" * 64,
    )
    assert decision.decision == "PROMOTE"
    assert decision.grounding_ci_95[0] <= decision.grounding_ci_95[1]
    assert decision.ml_test_score_passed == 4

    failing_metrics = {**passing_metrics, "recall_at_5": 0.50}
    with pytest.raises(EvaluationGateError):
        gate.enforce(
            stage_metrics=failing_metrics,
            case_scores=case_scores,
            corpus_sha256="a" * 64,
            config_sha256="b" * 64,
        )


def test_aiops_multi_window_burn_rate_prometheus_and_rcacopilot_triage() -> None:
    policy = SloPolicy(
        availability_target=0.99,
        latency_target=0.95,
        latency_threshold_ms=1000.0,
        long_window_seconds=3600,
        short_window_seconds=300,
        page_burn_rate=14.4,
        ticket_burn_rate=3.0,
        max_zero_citation_drift_ratio=0.25,
        max_rate_limited_ratio=0.20,
        minimum_requests_for_alert=5,
    )
    telemetry = TelemetryAggregator(long_window_seconds=3600, short_window_seconds=300)

    for _ in range(8):
        telemetry.record_http_request(status_code=200, duration_ms=40.0, now=1000.0)
        telemetry.record_rag_outcome(
            query_class=QueryClass.SIMPLE_LEGAL,
            cache_hit=False,
            citation_count=2,
            timings=StageTimings(retrieve_ms=35.0, total_ms=40.0),
            now=1000.0,
        )

    diag = IncidentDiagnostician(policy)
    healthy = diag.diagnose(telemetry.snapshot(now=1005.0))
    assert healthy.severity == "HEALTHY"
    assert healthy.root_cause_category == "NONE"

    prom_text = telemetry.render_prometheus(policy, now=1005.0)
    assert "traffic_law_qa_http_requests_total 8" in prom_text
    assert "traffic_law_qa_availability_burn_rate" in prom_text

    for _ in range(4):
        telemetry.record_http_request(status_code=503, duration_ms=1500.0, now=1010.0)
        telemetry.record_rag_outcome(
            query_class=QueryClass.COMPLEX_LEGAL,
            cache_hit=False,
            citation_count=0,
            timings=StageTimings(retrieve_ms=30.0, generate_ms=1450.0, total_ms=1500.0),
            now=1010.0,
        )

    incident = diag.diagnose(telemetry.snapshot(now=1012.0))
    assert incident.severity == "PAGE"
    assert incident.root_cause_category == "UPSTREAM_LLM_DEGRADATION"
    assert len(incident.runbook_actions) >= 2
