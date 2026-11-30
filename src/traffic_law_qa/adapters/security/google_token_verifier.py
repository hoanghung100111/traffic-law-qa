"""Google OAuth2 ID-token verifier adapter enforcing strict audience checks."""

import math
from typing import Any

from google.auth import exceptions as google_exceptions
from google.auth.transport.requests import Request as GoogleRequest
from google.oauth2 import id_token

from traffic_law_qa.domain.exceptions import (
    AuthenticationError,
    ConfigurationError,
    DependencyUnavailableError,
)


class GoogleTokenVerifierAdapter:
    """Verifies Google OAuth2 bearer ID tokens returning 'google:<sub>' identities."""

    def __init__(self, client_id: str | None, timeout_seconds: float = 5.0) -> None:
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0.0:
            raise ConfigurationError("Invalid Google OAuth timeout")
        self._client_id = (client_id or "").strip()
        self._timeout = timeout_seconds

    def _cert_request(self, url: str, method: str = "GET", **kwargs: Any) -> Any:
        kwargs.setdefault("timeout", self._timeout)
        return GoogleRequest()(url, method=method, **kwargs)

    def verify_bearer_token(self, token: str) -> str:
        """Validate bearer token length, signature, audience, subject claim."""
        if not token or len(token) > 8192:
            raise AuthenticationError("Authentication required")
        if not self._client_id:
            raise DependencyUnavailableError("Authentication audience is not configured")
        try:
            claims = id_token.verify_oauth2_token(
                token,
                self._cert_request,
                audience=self._client_id,
            )
        except ValueError as exc:
            raise AuthenticationError("Invalid credentials") from exc
        except google_exceptions.TransportError as exc:
            raise DependencyUnavailableError("Identity provider unreachable") from exc

        subject = claims.get("sub") if isinstance(claims, dict) else None
        if not isinstance(subject, str) or not subject.strip():
            raise AuthenticationError("Invalid subject claim")
        return f"google:{subject}"
