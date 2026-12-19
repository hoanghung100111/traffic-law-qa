"""Pure domain circuit breaker preventing cascading upstream provider failures."""

import time
from threading import Lock
from typing import Literal

CircuitState = Literal["closed", "open", "half_open"]


class CircuitBreaker:
    """Thread-safe three-state circuit breaker for external LLM or search dependencies."""

    def __init__(
        self,
        *,
        failure_threshold: int = 5,
        recovery_timeout_seconds: float = 30.0,
    ) -> None:
        self._threshold = max(1, failure_threshold)
        self._recovery_sec = max(1.0, recovery_timeout_seconds)
        self._lock = Lock()
        self._state: CircuitState = "closed"
        self._failures = 0
        self._opened_at = 0.0

    @property
    def state(self) -> CircuitState:
        """Return current circuit state transitioning open -> half_open after cooldown."""
        with self._lock:
            if self._state == "open" and (time.monotonic() - self._opened_at) >= self._recovery_sec:
                self._state = "half_open"
            return self._state

    def allow_request(self) -> bool:
        """Return True when an upstream attempt is permitted."""
        return self.state != "open"

    def record_success(self) -> None:
        """Reset failure counter closing the circuit."""
        with self._lock:
            self._failures = 0
            self._state = "closed"

    def record_failure(self) -> None:
        """Increment consecutive failures opening the circuit once threshold is reached."""
        with self._lock:
            self._failures += 1
            if self._failures >= self._threshold:
                self._state = "open"
                self._opened_at = time.monotonic()
