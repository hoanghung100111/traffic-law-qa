"""Integration tests for FastAPI routers, security headers, rate limits, BOLA defense."""

from collections.abc import Sequence
from pathlib import Path

from fastapi.testclient import TestClient
from tests.fakes import build_test_container

from traffic_law_qa.bootstrap import ApplicationContainer
from traffic_law_qa.config.loader import SettingsLoader
from traffic_law_qa.domain.entities import RetrievedChunk


def _build_client(tmp_path: Path, query_limit: int = 5) -> TestClient:
    root = Path(__file__).resolve().parents[2]
    env = {
        "CACHE_BACKEND": "memory",
        "DB_BACKEND": "sqlite",
        "CHAT_DB_PATH": str(tmp_path / "chat.sqlite3"),
        "RATE_LIMIT_ENABLED": "true",
    }
    settings = SettingsLoader(root_dir=root, env=env).load()
    sample_chunks: Sequence[RetrievedChunk] = (
        RetrievedChunk(
            chunk_id="nd168_d7_k3",
            score=0.95,
            loai_van_ban="nghi_dinh",
            so_hieu="168/2024/NĐ-CP",
            dieu_so=7,
            khoan_so=3,
            muc_phat_tu=800000,
            muc_phat_den=1000000,
            text="Phạt tiền từ 800.000 đồng đến 1.000.000 đồng đối với xe mô tô vượt đèn đỏ.",
        ),
    )
    container: ApplicationContainer = build_test_container(
        settings=settings,
        chunks=sample_chunks,
        query_rate_limit_override=query_limit,
    )
    return TestClient(container.http_app)


def test_query_endpoint_returns_citations_latency_and_security_headers(tmp_path: Path) -> None:
    with _build_client(tmp_path) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.headers["x-content-type-options"] == "nosniff"
        assert health.headers["x-frame-options"] == "DENY"
        assert "x-request-id" in health.headers

        resp = client.post("/query", json={"query": "vượt đèn đỏ xe máy bị phạt bao nhiêu"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["query_class"] == "simple_legal"
        assert body["cache_hit"] is False
        assert body["citations"] == ["Điều 7 Khoản 3 — 168/2024/NĐ-CP"]
        assert "latency_ms" in body
        assert "stage_timings_ms" in body

        cached = client.post("/query", json={"query": "vượt đèn đỏ xe máy bị phạt bao nhiêu"})
        assert cached.status_code == 200
        assert cached.json()["cache_hit"] is True

        ready = client.get("/ready")
        assert ready.status_code == 200
        home = client.get("/")
        assert home.status_code == 200

        enc = client.post("/encode", json={"texts": ["vượt đèn đỏ"]})
        assert enc.status_code == 200 and enc.json()["dim"] == 3

        ret = client.post("/retrieve", json={"query": "vượt đèn đỏ", "top_k": 2})
        assert ret.status_code == 200 and len(ret.json()["results"]) == 1

        fb = client.post(
            "/feedback",
            json={
                "rating": "down",
                "reason": "wrong_fine",
                "query_preview": "SĐT 0912345678 vượt đèn đỏ",
            },
        )
        assert fb.status_code == 202
        assert fb.json()["status"] == "recorded"

        ag = client.post("/run", json={"query": "vừa say rượu vừa vượt đèn đỏ"})
        assert ag.status_code == 200 and len(ag.json()["citations"]) == 1


def test_pentest_controls_mass_assignment_auth_idor_and_rate_limit(tmp_path: Path) -> None:
    with _build_client(tmp_path, query_limit=2) as client:
        mass = client.post("/query", json={"query": "hỏi", "is_admin": True})
        assert mass.status_code == 422

        blank = client.post("/query", json={"query": "   "})
        assert blank.status_code == 400

        unauth = client.get("/chat/sessions")
        assert unauth.status_code == 401
        assert unauth.headers.get("cache-control") == "no-store"

        alice_headers = {"Authorization": "Bearer test-token:alice"}
        bob_headers = {"Authorization": "Bearer test-token:bob"}

        created = client.post(
            "/chat/sessions", json={"title": "Phiên Alice"}, headers=alice_headers
        )
        assert created.status_code == 201
        session_id = created.json()["id"]

        idor_get = client.get(f"/chat/sessions/{session_id}/messages", headers=bob_headers)
        assert idor_get.status_code == 404

        idor_del = client.delete(f"/chat/sessions/{session_id}", headers=bob_headers)
        assert idor_del.status_code == 404

        msg = client.post(
            f"/chat/sessions/{session_id}/messages",
            json={"query": "vượt đèn đỏ xe máy bị phạt bao nhiêu"},
            headers=alice_headers,
        )
        assert msg.status_code == 200
        assert msg.json()["citations"] == ["Điều 7 Khoản 3 — 168/2024/NĐ-CP"]

        assert client.get("/chat/sessions", headers=alice_headers).status_code == 200
        assert client.get("/chat/sessions/page?limit=10", headers=alice_headers).status_code == 200
        assert (
            client.patch(
                f"/chat/sessions/{session_id}",
                json={"title": "Đổi tên"},
                headers=alice_headers,
            ).status_code
            == 200
        )
        assert (
            client.get(
                f"/chat/sessions/{session_id}/messages/page?limit=10",
                headers=alice_headers,
            ).status_code
            == 200
        )
        assert (
            client.delete(f"/chat/sessions/{session_id}", headers=alice_headers).status_code == 204
        )

        r1 = client.post("/query", json={"query": "vượt đèn đỏ phạt bao nhiêu"})
        r2 = client.post("/query", json={"query": "không đội mũ phạt bao nhiêu"})
        assert r1.status_code in (200, 429)
        if r1.status_code == 200 and r2.status_code == 200:
            r3 = client.post("/query", json={"query": "đi ngược chiều phạt bao nhiêu"})
            assert r3.status_code == 429
            assert "retry-after" in r3.headers


def test_appsec_chunked_body_limit_fail_closed_ops_and_disabled_docs() -> None:
    from fastapi import APIRouter

    from traffic_law_qa.adapters.http.app_factory import create_http_app
    from traffic_law_qa.adapters.http.ops_router import build_ops_router
    from traffic_law_qa.domain.incident_diagnostician import SloPolicy
    from traffic_law_qa.domain.telemetry_aggregator import TelemetryAggregator

    echo_router = APIRouter()

    @echo_router.post("/echo")
    async def _echo(payload: dict[str, object]) -> dict[str, object]:
        return payload

    ops_router = build_ops_router(
        telemetry=TelemetryAggregator(),
        slo_policy=SloPolicy(),
        ops_auth_token=None,
        require_auth=True,
    )
    app = create_http_app(
        title="Hardened Test App",
        routers=[echo_router, ops_router],
        max_body_bytes=256,
        enable_docs=False,
    )

    with TestClient(app) as client:
        assert client.get("/docs").status_code == 404
        assert client.get("/openapi.json").status_code == 404
        assert client.get("/metrics").status_code == 401
        assert client.get("/ops/diagnostics").status_code == 401

        def _oversized_stream():
            yield b'{"query":"'
            yield b"a" * 300
            yield b'"}'

        chunked_resp = client.post(
            "/echo",
            content=_oversized_stream(),
            headers={"Content-Type": "application/json"},
        )
        assert chunked_resp.status_code == 413
