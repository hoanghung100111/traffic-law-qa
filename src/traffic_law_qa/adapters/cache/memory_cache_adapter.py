"""Bounded in-memory LRU TTL answer cache adapter supporting local or L1 runtimes."""

import time
from collections import OrderedDict
from threading import Lock

from traffic_law_qa.domain.entities import Answer


class MemoryCacheAdapter:
    """Thread-safe exact-query LRU cache with version isolation plus TTL expiry."""

    def __init__(
        self,
        version: str,
        ttl_seconds: int,
        enabled: bool = True,
        max_entries: int = 1024,
    ) -> None:
        self._version = version
        self._ttl = ttl_seconds
        self._enabled = enabled
        self._max_entries = max(1, max_entries)
        self._lock = Lock()
        self._entries: OrderedDict[str, tuple[float, Answer]] = OrderedDict()

    def get(self, query: str) -> Answer | None:
        """Retrieve a non-expired cached Answer updating LRU order or return None."""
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
            self._entries.move_to_end(key)
            return answer

    def put(self, query: str, answer: Answer) -> None:
        """Store an Answer with bounded TTL evicting least-recently-used overflow."""
        if not self._enabled:
            return
        key = f"{self._version}:{query}"
        with self._lock:
            self._entries[key] = (time.monotonic() + self._ttl, answer)
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
