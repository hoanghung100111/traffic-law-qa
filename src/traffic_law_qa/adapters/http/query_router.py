"""FastAPI router serving public legal query, true SSE stream, health, readiness routes."""

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from dataclasses import asdict
from pathlib import Path
from threading import Event, Thread
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from traffic_law_qa.adapters.http.schemas import QueryRequestSchema, QueryResponseSchema
from traffic_law_qa.domain.exceptions import RateLimitError
from traffic_law_qa.ports.driving_port import QueryUseCasePort
from traffic_law_qa.ports.security_port import RateLimiterPort

_QUEUE_END = object()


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
) -> APIRouter:
    """Create public query router streaming unbuffered SSE bytes with clean cancellation."""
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

    @router.post("/query", response_model=QueryResponseSchema)
    def post_query(body: QueryRequestSchema, request: Request) -> QueryResponseSchema:
        _enforce_rate_limit(request)
        answer = query_use_case.execute(body.query)
        timings_dict = {k: float(v) for k, v in asdict(answer.timings).items()}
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
        cleaned_check = body.query.strip()
        if not cleaned_check:
            from traffic_law_qa.domain.exceptions import ValidationError

            raise ValidationError("Query must be non-empty within permitted length")

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[object] = asyncio.Queue(maxsize=32)
        cancel_event = Event()

        def producer() -> None:
            gen = query_use_case.execute_stream(body.query)
            try:
                for item in gen:
                    if cancel_event.is_set():
                        break
                    fut = asyncio.run_coroutine_threadsafe(queue.put(item), loop)
                    while not cancel_event.is_set():
                        try:
                            fut.result(timeout=0.25)
                            break
                        except TimeoutError:
                            continue
            except Exception as exc:  # noqa: BLE001
                if not cancel_event.is_set():
                    err_ev = {
                        "v": 1,
                        "event": "error",
                        "code": "stream_failure",
                        "recoverable": True,
                        "message": "Không thể hoàn tất luồng trả lời lúc này.",
                    }
                    _ = type(exc)
                    asyncio.run_coroutine_threadsafe(queue.put(err_ev), loop)
            finally:
                close_fn = getattr(gen, "close", None)
                if callable(close_fn):
                    close_fn()
                if not loop.is_closed():
                    asyncio.run_coroutine_threadsafe(queue.put(_QUEUE_END), loop)

        async def sse_generator() -> AsyncIterator[str]:
            _record_stream("open")
            worker = Thread(target=producer, name="sse-stream-producer", daemon=True)
            worker.start()
            cancelled = False
            try:
                while True:
                    if await request.is_disconnected():
                        cancelled = True
                        cancel_event.set()
                        break
                    try:
                        nxt = await asyncio.wait_for(queue.get(), timeout=heartbeat_seconds)
                    except TimeoutError:
                        yield ": heartbeat\n\n"
                        continue
                    if nxt is _QUEUE_END:
                        break
                    if isinstance(nxt, dict):
                        ev_type = str(nxt.get("event", "message"))
                        if ev_type == "error":
                            _record_stream("error")
                        payload = json.dumps(nxt, ensure_ascii=False)
                        yield f"event: {ev_type}\ndata: {payload}\n\n"
            except asyncio.CancelledError:
                cancelled = True
                cancel_event.set()
                raise
            finally:
                cancel_event.set()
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
