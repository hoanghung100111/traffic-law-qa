"""Cloud Run service-to-service IAM ID-token authentication adapter for httpx."""

from collections.abc import Generator, Iterable
from urllib.parse import urlsplit

import httpx
from google.auth.transport.requests import Request as GoogleAuthRequest
from google.oauth2 import id_token

from traffic_law_qa.domain.exceptions import ConfigurationError, DependencyUnavailableError


def _extract_https_origin(raw_url: str) -> str:
    parts = urlsplit(raw_url.strip())
    if parts.scheme != "https" or not parts.netloc or parts.username or parts.password:
        raise ConfigurationError("Google service-to-service auth requires clean HTTPS URLs")
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        raise ConfigurationError("Google service-to-service auth requires bare service origins")
    return f"{parts.scheme}://{parts.netloc}"


class GoogleServiceAuth(httpx.Auth):
    """Attaches Google IAM OIDC ID tokens to allowlisted internal HTTPS requests."""

    def __init__(self, target_urls: Iterable[str]) -> None:
        origins = {_extract_https_origin(url) for url in target_urls}
        if not origins:
            raise ConfigurationError("At least one target origin is required for Google auth")
        self._origins = origins
        self._auth_request = GoogleAuthRequest()

    def auth_flow(self, request: httpx.Request) -> Generator[httpx.Request, httpx.Response, None]:
        """Inject Bearer ID token matching the target Cloud Run service origin."""
        origin = f"{request.url.scheme}://{request.url.netloc.decode('ascii')}"
        if origin not in self._origins:
            raise ConfigurationError(f"Refusing unallowlisted internal origin: {origin}")
        try:
            token = id_token.fetch_id_token(self._auth_request, origin)
        except Exception as exc:  # noqa: BLE001
            raise DependencyUnavailableError("Unable to mint internal Cloud Run ID token") from exc
        request.headers["Authorization"] = f"Bearer {token}"
        yield request


def build_internal_http_auth(mode: str, target_urls: Iterable[str]) -> httpx.Auth | None:
    """Create httpx.Auth instance matching configured internal auth mode."""
    normalized = mode.strip().lower()
    if normalized == "none":
        return None
    if normalized == "google":
        return GoogleServiceAuth(target_urls)
    raise ConfigurationError(f"Unsupported INTERNAL_AUTH_MODE: {mode!r}")
