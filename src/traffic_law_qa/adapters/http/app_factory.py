"""FastAPI application factory registering routers, CORS, safe exception handlers."""

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from traffic_law_qa.adapters.http.middleware import SecurityTelemetryMiddleware
from traffic_law_qa.domain.exceptions import (
    AuthenticationError,
    AuthorizationError,
    DependencyUnavailableError,
    NotFoundError,
    RateLimitError,
    ValidationError,
)
from traffic_law_qa.ports.telemetry_port import TelemetryPort

logger = logging.getLogger(__name__)


def create_http_app(
    title: str,
    routers: list[APIRouter],
    cors_origins: tuple[str, ...] = (),
    max_body_bytes: int = 16384,
    web_dir: Path | None = None,
    on_shutdown: Callable[[], None] | None = None,
    telemetry: TelemetryPort | None = None,
    max_concurrent_requests: int = 64,
    admission_timeout_seconds: float = 3.0,
    enable_docs: bool = True,
) -> FastAPI:
    """Construct hardened FastAPI application mapping domain errors to safe HTTP codes."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if on_shutdown is not None:
                on_shutdown()

    app = FastAPI(
        title=title,
        version="1.0.0",
        docs_url="/docs" if enable_docs else None,
        openapi_url="/openapi.json" if enable_docs else None,
        redoc_url=None,
        lifespan=lifespan,
    )
    app.add_middleware(
        SecurityTelemetryMiddleware,
        max_body_bytes=max_body_bytes,
        telemetry=telemetry,
        max_concurrent_requests=max_concurrent_requests,
        admission_timeout_seconds=admission_timeout_seconds,
    )
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(cors_origins),
            allow_credentials=False,
            allow_methods=["GET", "POST", "PATCH", "DELETE"],
            allow_headers=["Authorization", "Content-Type", "X-Request-Id", "Idempotency-Key"],
        )

    if web_dir is not None and web_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=web_dir), name="assets")

    for router in routers:
        app.include_router(router)

    @app.exception_handler(ValidationError)
    async def handle_validation(_req: Request, exc: ValidationError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(AuthenticationError)
    async def handle_auth(_req: Request, exc: AuthenticationError) -> JSONResponse:
        return JSONResponse(
            status_code=401,
            content={"detail": str(exc)},
            headers={"Cache-Control": "no-store"},
        )

    @app.exception_handler(AuthorizationError)
    async def handle_authz(_req: Request, exc: AuthorizationError) -> JSONResponse:
        return JSONResponse(status_code=403, content={"detail": str(exc)})

    @app.exception_handler(NotFoundError)
    async def handle_not_found(_req: Request, exc: NotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(RateLimitError)
    async def handle_rate_limit(_req: Request, exc: RateLimitError) -> JSONResponse:
        return JSONResponse(
            status_code=429,
            content={"detail": str(exc)},
            headers={"Retry-After": str(exc.retry_after_seconds)},
        )

    @app.exception_handler(DependencyUnavailableError)
    async def handle_dependency(_req: Request, _exc: DependencyUnavailableError) -> JSONResponse:
        logger.warning("Upstream dependency unavailable", exc_info=True)
        return JSONResponse(
            status_code=503,
            content={"detail": "A required service is temporarily unavailable"},
        )

    @app.exception_handler(Exception)
    async def handle_unexpected(_req: Request, _exc: Exception) -> JSONResponse:
        logger.error("Unhandled internal server error", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error"},
        )

    return app
