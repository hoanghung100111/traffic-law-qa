"""FastAPI router serving public legal query, SSE stream, health, static UI routes."""

import json
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from traffic_law_qa.adapters.http.schemas import QueryRequestSchema, QueryResponseSchema
from traffic_law_qa.domain.exceptions import RateLimitError
from traffic_law_qa.ports.driving_port import QueryUseCasePort
from traffic_law_qa.ports.security_port import RateLimiterPort


def build_query_router(
    query_use_case: QueryUseCasePort,
    rate_limiter: RateLimiterPort,
    query_limit_per_window: int,
    rate_window_seconds: int,
    web_dir: Path | None = None,
) -> APIRouter:
    """Create public query router bound strictly to driving port interfaces."""
    router = APIRouter(tags=["query"])

    def _enforce_rate_limit(request: Request) -> None:
        client_host = request.client.host if request.client else "anonymous"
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

    if web_dir is not None and (web_dir / "index.html").is_file():

        @router.get("/", include_in_schema=False)
        def serve_index() -> FileResponse:
            return FileResponse(web_dir / "index.html")

    @router.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @router.get("/ready")
    def ready() -> JSONResponse:
        return JSONResponse(status_code=200, content={"status": "ready"})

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
    def post_query_stream(body: QueryRequestSchema, request: Request) -> StreamingResponse:
        _enforce_rate_limit(request)
        events = list(query_use_case.execute_stream(body.query))

        def sse_generator() -> Iterator[str]:
            for item in events:
                ev_type = str(item.get("event", "message"))
                payload = json.dumps(item, ensure_ascii=False)
                yield f"event: {ev_type}\ndata: {payload}\n\n"

        return StreamingResponse(
            sse_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    return router
