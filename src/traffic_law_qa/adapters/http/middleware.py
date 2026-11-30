"""ASGI middleware enforcing request correlation, redacted telemetry, security headers."""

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
    """Applies body limits, correlation IDs, security headers, structured JSON logs."""

    def __init__(
        self,
        app: object,
        max_body_bytes: int = 16384,
        telemetry: TelemetryPort | None = None,
    ) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self._max_body = max_body_bytes
        self._telemetry = telemetry

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        """Process request recording redacted duration telemetry plus defense headers."""
        incoming_id = request.headers.get(REQUEST_ID_HEADER, "")
        req_id = incoming_id if VALID_ID_PATTERN.fullmatch(incoming_id) else uuid.uuid4().hex
        token = _request_id_ctx.set(req_id)
        started = time.perf_counter()
        status_code = 500

        try:
            content_length = request.headers.get("content-length")
            if content_length and content_length.isdigit() and int(content_length) > self._max_body:
                response: Response = JSONResponse(
                    status_code=413,
                    content={"detail": "Request payload exceeds maximum size"},
                )
            else:
                response = await call_next(request)
            status_code = response.status_code
        finally:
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
        if request.url.path == "/chat" or request.url.path.startswith("/chat/"):
            response.headers["Cache-Control"] = "no-store"
        return response
