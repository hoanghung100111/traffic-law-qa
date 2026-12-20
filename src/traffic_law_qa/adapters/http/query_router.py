"""FastAPI router serving public legal query, native async SSE stream, health, and readiness."""

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator, Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from traffic_law_qa.adapters.http.schemas import (
    FeedbackRequestSchema,
    QueryRequestSchema,
    QueryResponseSchema,
)
from traffic_law_qa.domain.exceptions import RateLimitError, ValidationError
from traffic_law_qa.domain.legal_answer_verifier import LegalAnswerVerifier
from traffic_law_qa.ports.driving_port import QueryUseCasePort
from traffic_law_qa.ports.security_port import RateLimiterPort

logger = logging.getLogger("traffic_law_qa.feedback")


def _resolve_client_ip(request: Request, trusted_proxy_hops: int = 0) -> str:
    if trusted_proxy_hops > 0:
        forwarded = request.headers.get("x-forwarded-for", "")
        hops = [part.strip() for part in forwarded.split(",") if part.strip()]
        if hops:
            idx = max(0, len(hops) - trusted_proxy_hops)
            return hops[idx]
    return request.client.host if request.client else "anonymous"


def build_query_router(
    query_use_case: QueryUseCasePort,
    rate_limiter: RateLimiterPort,
    query_limit_per_window: int,
    rate_window_seconds: int,
    web_dir: Path | None = None,
    readiness_check: Callable[[], dict[str, Any]] | None = None,
    telemetry: Any = None,
    trusted_proxy_hops: int = 0,
    heartbeat_seconds: float = 12.0,
    trace_observer: Any = None,
) -> APIRouter:
    """Create public query router streaming native async SSE with zero per-request threads."""
    router = APIRouter(tags=["query"])

    def _enforce_rate_limit(request: Request) -> None:
        client_host = _resolve_client_ip(request, trusted_proxy_hops)
        decision = rate_limiter.allow_request(
            key=f"query:{client_host}",
            limit=query_limit_per_window,
            window_seconds=rate_window_seconds,
        )
        if not decision.allowed:
            raise RateLimitError(
                "Query rate limit exceeded",
                retry_after_seconds=decision.retry_after_seconds,
            )

    def _record_stream(kind: str) -> None:
        fn = getattr(telemetry, "record_stream_event", None)
        if callable(fn):
            fn(kind)

    if web_dir is not None and (web_dir / "index.html").is_file():

        @router.get("/", include_in_schema=False)
        def serve_index() -> FileResponse:
            return FileResponse(web_dir / "index.html")

    @router.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @router.get("/ready")
    def ready() -> JSONResponse:
        if readiness_check is None:
            return JSONResponse(status_code=200, content={"status": "ready"})
        report = readiness_check()
        is_ready = bool(report.get("ready", True))
        return JSONResponse(
            status_code=200 if is_ready else 503,
            content={"status": "ready" if is_ready else "degraded", "checks": report},
            headers={"Cache-Control": "no-store"},
        )

    @router.post("/feedback")
    def post_feedback(body: FeedbackRequestSchema, request: Request) -> JSONResponse:
        _enforce_rate_limit(request)
        record_fn = getattr(telemetry, "record_feedback", None)
        if callable(record_fn):
            record_fn(rating=body.rating)
        safe_preview = LegalAnswerVerifier.redact_pii(body.query_preview.strip())[:160]
        logger.info(
            json.dumps(
                {
                    "event": "user_feedback",
                    "rating": body.rating,
                    "reason": body.reason,
                    "query_preview": safe_preview,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
        return JSONResponse(
            status_code=202,
            content={"status": "recorded", "rating": body.rating},
            headers={"Cache-Control": "no-store"},
        )

    @router.post("/query", response_model=QueryResponseSchema)
    def post_query(body: QueryRequestSchema, request: Request) -> QueryResponseSchema:
        _enforce_rate_limit(request)
        answer = query_use_case.execute(body.query)
        timings_dict = {k: float(v) for k, v in asdict(answer.timings).items()}
        trace_fn = getattr(trace_observer, "record_rag_trace", None)
        if callable(trace_fn):
            trace_fn(
                trace_id=request.headers.get("x-request-id", "") or "query",
                query=answer.query,
                answer=answer.answer,
                query_class=str(answer.query_class),
                citations=answer.citations,
                verified=bool(answer.citations) or str(answer.query_class) == "out_of_scope",
                latency_ms=answer.timings.total_ms,
                cache_hit=answer.cache_hit,
            )
        return QueryResponseSchema(
            query=answer.query,
            answer=answer.answer,
            query_class=str(answer.query_class),
            difficulty=answer.difficulty,
            cache_hit=answer.cache_hit,
            citations=list(answer.citations),
            latency_ms=answer.timings.total_ms,
            stage_timings_ms=timings_dict,
        )

    @router.post("/query/stream")
    async def post_query_stream(body: QueryRequestSchema, request: Request) -> StreamingResponse:
        _enforce_rate_limit(request)
        if not body.query.strip():
            raise ValidationError("Query must be non-empty within permitted length")

        async def _open_event_stream() -> AsyncIterator[dict[str, object]]:
            async_fn = getattr(query_use_case, "execute_stream_async", None)
            if callable(async_fn):
                async for item in async_fn(body.query):
                    yield item
                return
            for item in query_use_case.execute_stream(body.query):
                yield item

        async def sse_generator() -> AsyncIterator[str]:
            _record_stream("open")
            cancelled = False
            event_iter = _open_event_stream()
            stream_meta: dict[str, Any] = {
                "query_class": "",
                "citations": (),
                "cache_hit": False,
            }
            stream_deltas: list[str] = []

            async def _next_event() -> dict[str, object]:
                return await event_iter.__anext__()

            next_task: asyncio.Task[dict[str, object]] | None = None
            try:
                while True:
                    if await request.is_disconnected():
                        cancelled = True
                        break
                    if next_task is None:
                        next_task = asyncio.create_task(_next_event())
                    done, _ = await asyncio.wait({next_task}, timeout=heartbeat_seconds)
                    if not done:
                        yield ": heartbeat\n\n"
                        continue
                    try:
                        nxt = next_task.result()
                    except StopAsyncIteration:
                        next_task = None
                        break
                    next_task = None
                    ev_type = str(nxt.get("event", "message"))
                    if ev_type == "error":
                        _record_stream("error")
                    elif ev_type == "metadata":
                        raw_cites = nxt.get("citations")
                        stream_meta["query_class"] = str(nxt.get("query_class", ""))
                        stream_meta["cache_hit"] = bool(nxt.get("cache_hit", False))
                        stream_meta["citations"] = (
                            tuple(str(c) for c in raw_cites) if isinstance(raw_cites, list) else ()
                        )
                    elif ev_type == "delta" and isinstance(nxt.get("content"), str):
                        stream_deltas.append(str(nxt["content"]))
                    elif ev_type == "done":
                        trace_fn = getattr(trace_observer, "record_rag_trace", None)
                        if callable(trace_fn):
                            raw_lat = nxt.get("latency_ms", 0.0)
                            lat_ms = float(raw_lat) if isinstance(raw_lat, (int, float)) else 0.0
                            trace_fn(
                                trace_id=request.headers.get("x-request-id", "") or "query_stream",
                                query=body.query,
                                answer="".join(stream_deltas),
                                query_class=stream_meta["query_class"],
                                citations=stream_meta["citations"],
                                verified=str(nxt.get("verification_status", "verified"))
                                == "verified",
                                latency_ms=lat_ms,
                                cache_hit=stream_meta["cache_hit"],
                            )
                    payload = json.dumps(nxt, ensure_ascii=False)
                    yield f"event: {ev_type}\ndata: {payload}\n\n"
            except asyncio.CancelledError:
                cancelled = True
                raise
            except Exception:  # noqa: BLE001
                _record_stream("error")
                err_ev = {
                    "v": 1,
                    "event": "error",
                    "code": "stream_failure",
                    "recoverable": True,
                    "message": "Không thể hoàn tất luồng trả lời lúc này.",
                }
                yield f"event: error\ndata: {json.dumps(err_ev, ensure_ascii=False)}\n\n"
            finally:
                if next_task is not None and not next_task.done():
                    next_task.cancel()
                aclose = getattr(event_iter, "aclose", None)
                if callable(aclose):
                    with contextlib.suppress(Exception):
                        await aclose()
                if cancelled:
                    _record_stream("cancel")
                _record_stream("close")

        return StreamingResponse(
            sse_generator(),
            media_type="text/event-stream; charset=utf-8",
            headers={
                "Cache-Control": "no-cache, no-store, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return router
