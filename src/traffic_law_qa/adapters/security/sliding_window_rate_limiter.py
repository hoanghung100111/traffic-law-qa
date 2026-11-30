"""Thread-safe sliding-window rate limiter protecting expensive RAG endpoints."""

import math
import time
from collections import deque
from threading import Lock

from traffic_law_qa.domain.value_objects import RateLimitDecision


class SlidingWindowRateLimiter:
    """Tracks per-caller request timestamps within bounded sliding windows."""

    def __init__(self, enabled: bool = True, max_tracked_keys: int = 10000) -> None:
        self._enabled = enabled
        self._max_keys = max_tracked_keys
        self._lock = Lock()
        self._windows: dict[str, deque[float]] = {}

    def allow_request(
        self,
        key: str,
        limit: int,
        window_seconds: int,
    ) -> RateLimitDecision:
        """Record request timestamp when under quota or compute Retry-After seconds."""
        if not self._enabled:
            return RateLimitDecision(allowed=True, remaining=limit, retry_after_seconds=0)
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            if key not in self._windows and len(self._windows) >= self._max_keys:
                oldest_key = next(iter(self._windows))
                del self._windows[oldest_key]
            bucket = self._windows.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= limit:
                retry_after = max(1, math.ceil(bucket[0] + window_seconds - now))
                return RateLimitDecision(
                    allowed=False,
                    remaining=0,
                    retry_after_seconds=retry_after,
                )
            bucket.append(now)
            return RateLimitDecision(
                allowed=True,
                remaining=max(0, limit - len(bucket)),
                retry_after_seconds=0,
            )
