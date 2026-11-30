"""In-memory TTL answer cache adapter supporting local or disabled-Redis runtimes."""

import time
from threading import Lock

from traffic_law_qa.domain.entities import Answer


class MemoryCacheAdapter:
    """Thread-safe exact-query cache with version isolation plus TTL expiry."""

    def __init__(self, version: str, ttl_seconds: int, enabled: bool = True) -> None:
        self._version = version
        self._ttl = ttl_seconds
        self._enabled = enabled
        self._lock = Lock()
        self._entries: dict[str, tuple[float, Answer]] = {}

    def get(self, query: str) -> Answer | None:
        """Retrieve a non-expired cached Answer or return None."""
        if not self._enabled:
            return None
        key = f"{self._version}:{query}"
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            expires_at, answer = entry
            if now >= expires_at:
                del self._entries[key]
                return None
            return answer

    def put(self, query: str, answer: Answer) -> None:
        """Store an Answer with bounded TTL."""
        if not self._enabled:
            return
        key = f"{self._version}:{query}"
        with self._lock:
            self._entries[key] = (time.monotonic() + self._ttl, answer)
