"""FastAPI router exposing access-controlled Prometheus /metrics plus /ops/diagnostics."""

import hmac
from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse

from traffic_law_qa.domain.exceptions import AuthenticationError
from traffic_law_qa.domain.incident_diagnostician import IncidentDiagnostician, SloPolicy
from traffic_law_qa.domain.telemetry_aggregator import TelemetryAggregator


def build_ops_router(
    telemetry: TelemetryAggregator,
    slo_policy: SloPolicy,
    ops_auth_token: str | None = None,
    require_auth: bool = False,
) -> APIRouter:
    """Create operational observability router guarded by bearer secret (fail-closed in prod)."""
    router = APIRouter(tags=["observability"])
    diagnostician = IncidentDiagnostician(slo_policy)
    expected = (ops_auth_token or "").strip()

    def _require_ops_access(request: Request) -> None:
        if not expected:
            if require_auth:
                raise AuthenticationError("Observability bearer token is not configured")
            return
        auth = request.headers.get("authorization", "")
        prefix = "Bearer "
        token = auth[len(prefix) :].strip() if auth.startswith(prefix) else ""
        if not token or not hmac.compare_digest(token.encode("utf-8"), expected.encode("utf-8")):
            raise AuthenticationError("Valid observability bearer token required")

    @router.get("/metrics", include_in_schema=False)
    def prometheus_metrics(request: Request) -> Response:
        _require_ops_access(request)
        body = telemetry.render_prometheus(slo_policy)
        return PlainTextResponse(
            content=body,
            media_type="text/plain; version=0.0.4; charset=utf-8",
            headers={"Cache-Control": "no-store"},
        )

    @router.get("/ops/diagnostics")
    def ops_diagnostics(request: Request) -> JSONResponse:
        _require_ops_access(request)
        snapshot = telemetry.snapshot(latency_threshold_ms=slo_policy.latency_threshold_ms)
        diagnosis = diagnostician.diagnose(snapshot)
        payload: dict[str, Any] = {
            "diagnosis": asdict(diagnosis),
            "telemetry": asdict(snapshot),
        }
        return JSONResponse(content=payload, headers={"Cache-Control": "no-store"})

    return router
