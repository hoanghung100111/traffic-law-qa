"""Integration tests for Prometheus /metrics, AIOps /ops/diagnostics, DataOps, MLOps CLI."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from tests.fakes import build_test_container

from traffic_law_qa.cli import main as cli_main
from traffic_law_qa.config.loader import SettingsLoader
from traffic_law_qa.domain.entities import RetrievedChunk


def test_prometheus_metrics_and_aiops_diagnostics_endpoints(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    settings = SettingsLoader(
        root_dir=root,
        env={"CACHE_BACKEND": "memory", "CHAT_DB_PATH": str(tmp_path / "ops.sqlite3")},
    ).load()
    chunk = RetrievedChunk(
        chunk_id="dieu_7_khoan_7",
        score=0.95,
        loai_van_ban="nghi_dinh",
        so_hieu="168/2024/NĐ-CP",
        dieu_so=7,
        khoan_so=7,
        muc_phat_tu=4000000,
        muc_phat_den=6000000,
        text="Vượt đèn đỏ xe mô tô.",
    )
    container = build_test_container(settings=settings, chunks=(chunk,))

    with TestClient(container.http_app) as client:
        for _ in range(6):
            resp = client.post("/query", json={"query": "vượt đèn đỏ xe máy bị phạt bao nhiêu"})
            assert resp.status_code == 200

        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        assert "traffic_law_qa_http_requests_total 6" in metrics_resp.text
        assert "traffic_law_qa_availability_burn_rate" in metrics_resp.text

        diag_resp = client.get("/ops/diagnostics")
        assert diag_resp.status_code == 200
        assert diag_resp.headers.get("cache-control") == "no-store"
        body = diag_resp.json()
        assert body["diagnosis"]["severity"] == "HEALTHY"
        assert body["telemetry"]["total_requests"] == 6


def test_cli_dataops_audit_and_mlops_promotion_gate(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc_audit = cli_main(["dataops-audit"])
    assert rc_audit == 0
    audit_json = json.loads(capsys.readouterr().out)
    assert audit_json["passed"] is True
    assert audit_json["total_chunks"] == 837
    assert audit_json["law_chunks"] == 507
    assert audit_json["decree_chunks"] == 330

    sample_ablation = {
        "retrieval_ablation": {
            "3_plus_reference_graph": {
                "cases": 22,
                "recall_at_5": 0.8864,
                "mrr_at_5": 0.6985,
                "ndcg_at_5": 0.7301,
                "grounding_score": 0.9545,
                "retrieval_p95_ms": 102.82,
            }
        }
    }
    ablation_file = tmp_path / "ablation.json"
    ablation_file.write_text(json.dumps(sample_ablation), encoding="utf-8")

    rc_gate = cli_main(["mlops-gate", "--report", str(ablation_file)])
    assert rc_gate == 0
    gate_json = json.loads(capsys.readouterr().out)
    assert gate_json["decision"] == "PROMOTE"
    assert gate_json["ml_test_score_passed"] == 4
