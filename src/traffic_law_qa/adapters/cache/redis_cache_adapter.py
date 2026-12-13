"""Redis exact-query cache adapter with deterministic TTL jitter plus graceful fallback."""

import hashlib
import json
import logging
from typing import Any

import redis

from traffic_law_qa.domain.entities import Answer
from traffic_law_qa.domain.value_objects import QueryClass, QueryDifficulty

logger = logging.getLogger(__name__)


class RedisCacheAdapter:
    """Stores exact-match legal answers in Redis without blocking caller on outage."""

    def __init__(
        self,
        client: Any,
        version: str,
        ttl_seconds: int,
        ttl_jitter_ratio: float = 0.10,
    ) -> None:
        self._client = client
        self._version = version
        self._ttl = ttl_seconds
        self._jitter_ratio = max(0.0, min(0.30, ttl_jitter_ratio))

    def _build_key(self, query: str) -> str:
        digest = hashlib.sha256(query.encode("utf-8")).hexdigest()
        return f"cache:exact:{self._version}:{digest}"

    def _jittered_ttl(self, key: str) -> int:
        if self._jitter_ratio <= 0.0 or self._ttl <= 2:
            return self._ttl
        bucket = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:4], 16) / 65535.0
        factor = 1.0 + self._jitter_ratio * (2.0 * bucket - 1.0)
        return max(1, round(self._ttl * factor))

    def get(self, query: str) -> Answer | None:
        """Fetch a cached Answer from Redis returning None upon miss or failure."""
        try:
            raw = self._client.get(self._build_key(query))
            if not raw:
                return None
            payload = json.loads(raw)
            return Answer(
                query=str(payload["query"]),
                answer=str(payload["answer"]),
                query_class=QueryClass(str(payload["query_class"])),
                difficulty=(
                    QueryDifficulty(payload["difficulty"]) if payload.get("difficulty") else None
                ),
                cache_hit=True,
                citations=tuple(payload.get("citations", ())),
            )
        except (redis.RedisError, ValueError, KeyError, TypeError):
            logger.warning("Redis cache lookup degraded cleanly", exc_info=True)
            return None

    def put(self, query: str, answer: Answer) -> None:
        """Serialize an Answer into Redis with jittered TTL preventing expiry storms."""
        redis_key = self._build_key(query)
        serialized = json.dumps(
            {
                "query": answer.query,
                "answer": answer.answer,
                "query_class": str(answer.query_class),
                "difficulty": str(answer.difficulty) if answer.difficulty else None,
                "citations": list(answer.citations),
            },
            ensure_ascii=False,
        )
        try:
            self._client.setex(redis_key, self._jittered_ttl(redis_key), serialized)
        except redis.RedisError:
            logger.warning("Redis cache write degraded cleanly", exc_info=True)
