"""ASGI middleware enforcing admission control, correlation, telemetry, security headers."""

import asyncio
import contextvars
import json
import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable

import httpx
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from traffic_law_qa.ports.telemetry_port import TelemetryPort

REQUEST_ID_HEADER = "X-Request-Id"
VALID_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_EXEMPT_ADMISSION_PATHS = frozenset({"/health", "/ready", "/metrics", "/ops/diagnostics"})
_request_id_ctx: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "traffic_law_qa_request_id",
    default=None,
)
logger = logging.getLogger("traffic_law_qa.telemetry")


def current_request_id() -> str | None:
    """Return active correlation ID bound to the current execution context."""
    return _request_id_ctx.get()


def inject_outbound_request_id(request: httpx.Request) -> None:
    """Propagate correlation ID onto outbound internal HTTP requests."""
    req_id = current_request_id()
    if req_id and REQUEST_ID_HEADER not in request.headers:
        request.headers[REQUEST_ID_HEADER] = req_id


class SecurityTelemetryMiddleware(BaseHTTPMiddleware):
    """Applies admission semaphore, body limits, correlation IDs, security headers."""

    def __init__(
        self,
        app: object,
        max_body_bytes: int = 16384,
        telemetry: TelemetryPort | None = None,
        max_concurrent_requests: int = 64,
        admission_timeout_seconds: float = 3.0,
    ) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self._max_body = max_body_bytes
        self._telemetry = telemetry
        self._semaphore = asyncio.Semaphore(max(1, max_concurrent_requests))
        self._admission_timeout = max(0.05, admission_timeout_seconds)

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        """Process request with bounded concurrency, redacted logs, hardened headers."""
        incoming_id = request.headers.get(REQUEST_ID_HEADER, "")
        req_id = incoming_id if VALID_ID_PATTERN.fullmatch(incoming_id) else uuid.uuid4().hex
        token = _request_id_ctx.set(req_id)
        started = time.perf_counter()
        status_code = 500
        acquired = False
        needs_slot = request.url.path not in _EXEMPT_ADMISSION_PATHS

        try:
            content_length = request.headers.get("content-length")
            payload_too_large = False
            if content_length and content_length.isdigit():
                payload_too_large = int(content_length) > self._max_body
            elif request.method in ("POST", "PUT", "PATCH"):
                chunks: list[bytes] = []
                total_bytes = 0
                async for chunk in request.stream():
                    total_bytes += len(chunk)
                    if total_bytes > self._max_body:
                        payload_too_large = True
                        break
                    chunks.append(chunk)
                if not payload_too_large:
                    request._body = b"".join(chunks)

            if payload_too_large:
                response: Response = JSONResponse(
                    status_code=413,
                    content={"detail": "Request payload exceeds maximum size"},
                )
            elif needs_slot:
                try:
                    await asyncio.wait_for(
                        self._semaphore.acquire(), timeout=self._admission_timeout
                    )
                    acquired = True
                except TimeoutError:
                    rej_fn = getattr(self._telemetry, "record_admission_rejection", None)
                    if callable(rej_fn):
                        rej_fn()
                    response = JSONResponse(
                        status_code=503,
                        content={"detail": "Server at capacity; please retry shortly"},
                        headers={"Retry-After": "2"},
                    )
                else:
                    response = await call_next(request)
            else:
                response = await call_next(request)
            status_code = response.status_code
        finally:
            if acquired:
                self._semaphore.release()
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
            route = request.scope.get("route")
            route_path = getattr(route, "path", request.url.path)
            if self._telemetry is not None and route_path not in ("/metrics", "/ops/diagnostics"):
                self._telemetry.record_http_request(status_code=status_code, duration_ms=elapsed_ms)
            logger.info(
                json.dumps(
                    {
                        "event": "http_request",
                        "request_id": req_id,
                        "method": request.method,
                        "route": route_path,
                        "status": status_code,
                        "duration_ms": elapsed_ms,
                    },
                    separators=(",", ":"),
                )
            )
            _request_id_ctx.reset(token)

        response.headers[REQUEST_ID_HEADER] = req_id
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault(
            "Permissions-Policy",
            "geolocation=(), microphone=(), camera=()",
        )
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; "
            "script-src 'self'; img-src 'self' data:; connect-src 'self'",
        )
        is_https = (
            request.url.scheme == "https"
            or request.headers.get("x-forwarded-proto", "").lower() == "https"
        )
        if is_https:
            response.headers.setdefault(
                "Strict-Transport-Security", "max-age=63072000; includeSubDomains"
            )
        if request.url.path == "/chat" or request.url.path.startswith("/chat/"):
            response.headers["Cache-Control"] = "no-store"
        return response
