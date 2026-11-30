"""Abstract port contracts for bearer token verification or request quotas."""

from typing import Protocol

from traffic_law_qa.domain.value_objects import RateLimitDecision


class TokenVerifierPort(Protocol):
    """Verifies caller bearer credentials returning a canonical user ID."""

    def verify_bearer_token(self, token: str) -> str: ...


class RateLimiterPort(Protocol):
    """Enforces sliding-window request rate quotas per caller identity."""

    def allow_request(
        self,
        key: str,
        limit: int,
        window_seconds: int,
    ) -> RateLimitDecision: ...
