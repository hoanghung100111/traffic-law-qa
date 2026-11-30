"""FastAPI router exposing Prometheus /metrics plus RCACopilot /ops/diagnostics."""

from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, Response
from fastapi.responses import JSONResponse, PlainTextResponse

from traffic_law_qa.domain.incident_diagnostician import IncidentDiagnostician, SloPolicy
from traffic_law_qa.domain.telemetry_aggregator import TelemetryAggregator


def build_ops_router(
    telemetry: TelemetryAggregator,
    slo_policy: SloPolicy,
) -> APIRouter:
    """Create operational observability router exporting Prometheus plus RCA JSON."""
    router = APIRouter(tags=["observability"])
    diagnostician = IncidentDiagnostician(slo_policy)

    @router.get("/metrics", include_in_schema=False)
    def prometheus_metrics() -> Response:
        body = telemetry.render_prometheus(slo_policy)
        return PlainTextResponse(
            content=body,
            media_type="text/plain; version=0.0.4; charset=utf-8",
            headers={"Cache-Control": "no-store"},
        )

    @router.get("/ops/diagnostics")
    def ops_diagnostics() -> JSONResponse:
        snapshot = telemetry.snapshot(latency_threshold_ms=slo_policy.latency_threshold_ms)
        diagnosis = diagnostician.diagnose(snapshot)
        payload: dict[str, Any] = {
            "diagnosis": asdict(diagnosis),
            "telemetry": asdict(snapshot),
        }
        return JSONResponse(content=payload, headers={"Cache-Control": "no-store"})

    return router
