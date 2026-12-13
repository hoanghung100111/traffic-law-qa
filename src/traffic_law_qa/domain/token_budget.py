"""Pure domain FinOps sliding-window token budget tracker protecting provider TPM quotas."""

import time
from collections import deque
from dataclasses import dataclass
from threading import Lock


@dataclass(frozen=True)
class TokenBudgetDecision:
    """Outcome of checking per-request and global rolling-minute token budgets."""

    allowed: bool
    remaining_tokens: int
    retry_after_seconds: int = 0


class TokenBudgetTracker:
    """Enforces per-request token ceiling and cluster-local rolling TPM admission budget."""

    def __init__(
        self,
        *,
        max_tokens_per_minute: int = 250_000,
        max_tokens_per_request: int = 4_096,
        window_seconds: int = 60,
        enabled: bool = True,
    ) -> None:
        self._max_tpm = max(1_000, max_tokens_per_minute)
        self._max_req = max(256, max_tokens_per_request)
        self._window = max(1, window_seconds)
        self._enabled = enabled
        self._lock = Lock()
        self._events: deque[tuple[float, int]] = deque()
        self._used = 0

    def reserve(self, estimated_tokens: int, now: float | None = None) -> TokenBudgetDecision:
        """Reserve token budget for an upcoming LLM call or reject when over TPM ceiling."""
        if not self._enabled:
            return TokenBudgetDecision(allowed=True, remaining_tokens=self._max_tpm)
        req_tokens = max(1, estimated_tokens)
        if req_tokens > self._max_req:
            return TokenBudgetDecision(allowed=False, remaining_tokens=0, retry_after_seconds=0)
        ts = time.monotonic() if now is None else now
        cutoff = ts - self._window
        with self._lock:
            while self._events and self._events[0][0] <= cutoff:
                _, old_toks = self._events.popleft()
                self._used = max(0, self._used - old_toks)
            if self._used + req_tokens > self._max_tpm:
                wait = (
                    max(1, int(self._events[0][0] + self._window - ts) + 1) if self._events else 5
                )
                return TokenBudgetDecision(
                    allowed=False,
                    remaining_tokens=max(0, self._max_tpm - self._used),
                    retry_after_seconds=wait,
                )
            self._events.append((ts, req_tokens))
            self._used += req_tokens
            return TokenBudgetDecision(
                allowed=True,
                remaining_tokens=max(0, self._max_tpm - self._used),
            )
