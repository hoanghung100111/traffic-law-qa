"""Exact-question cache, isolated by corpus/application version."""
import hashlib
import json
import os
import redis

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
CACHE_VERSION = os.getenv("CACHE_VERSION", "v1")
CACHE_TTL = int(os.getenv("CACHE_TTL_SECONDS", "86400"))

class SemanticCache:
    def __init__(self):
        self._r = redis.from_url(REDIS_URL, decode_responses=True,
                                 socket_connect_timeout=0.2, socket_timeout=0.2)

    def _key(self, query: str) -> str:
        digest = hashlib.sha256(query.encode("utf-8")).hexdigest()
        return f"cache:exact:{CACHE_VERSION}:{digest}"

    def get(self, query: str) -> dict | None:
        raw = self._r.get(self._key(query))
        return json.loads(raw) if raw else None

    def set(self, query: str, response: dict) -> None:
        self._r.setex(self._key(query), CACHE_TTL, json.dumps(response, ensure_ascii=False))
