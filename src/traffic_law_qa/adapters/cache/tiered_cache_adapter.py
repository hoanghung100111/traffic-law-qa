"""Two-level L1 RAM plus L2 Redis exact or semantic cache adapters for Cloud Run."""

import hashlib
import json
import logging
from collections.abc import Sequence
from typing import Any

import redis

from traffic_law_qa.adapters.cache.memory_cache_adapter import MemoryCacheAdapter
from traffic_law_qa.domain.entities import Answer
from traffic_law_qa.domain.legal_query_analyzer import AnalyzedQuery
from traffic_law_qa.domain.semantic_cache import GuardedSemanticCache
from traffic_law_qa.ports.cache_port import AnswerCachePort

logger = logging.getLogger(__name__)


class TieredAnswerCacheAdapter:
    """Combines fast process-local L1 LRU cache with shared distributed L2 Redis."""

    def __init__(
        self,
        l1_cache: MemoryCacheAdapter,
        l2_cache: AnswerCachePort,
    ) -> None:
        self._l1 = l1_cache
        self._l2 = l2_cache

    def get(self, query: str) -> Answer | None:
        """Check L1 memory first then backfill from L2 Redis upon hit."""
        local_hit = self._l1.get(query)
        if local_hit is not None:
            return local_hit
        shared_hit = self._l2.get(query)
        if shared_hit is not None:
            self._l1.put(query, shared_hit)
        return shared_hit

    def put(self, query: str, answer: Answer) -> None:
        """Write answer into both local L1 LRU plus shared L2 Redis cache."""
        self._l1.put(query, answer)
        self._l2.put(query, answer)


class DistributedGuardedSemanticCache(GuardedSemanticCache):
    """Extends GuardedSemanticCache with shared Redis partition backing across replicas."""

    def __init__(
        self,
        *,
        redis_client: Any = None,
        version: str = "v1",
        similarity_threshold: float = 0.93,
        ttl_seconds: int = 86400,
        max_entries_per_partition: int = 64,
        enabled: bool = True,
    ) -> None:
        super().__init__(
            version=version,
            similarity_threshold=similarity_threshold,
            ttl_seconds=ttl_seconds,
            max_entries_per_partition=max_entries_per_partition,
            enabled=enabled,
        )
        self._redis = redis_client
        self._redis_cap = max(1, max_entries_per_partition)
        self._redis_ttl = ttl_seconds

    def _redis_partition_key(self, analyzed: AnalyzedQuery | None) -> str:
        pkey = self.build_partition_key(self.version, analyzed)
        digest = hashlib.sha256(pkey.encode("utf-8")).hexdigest()[:32]
        return f"cache:sem:{digest}"

    def get(
        self,
        vector: Sequence[float],
        analyzed: AnalyzedQuery | None,
        now: float | None = None,
    ) -> Answer | None:
        """Lookup L1 partition in RAM then fallback to shared Redis partition entries."""
        local = super().get(vector, analyzed, now=now)
        if local is not None or self._redis is None or not self.enabled:
            return local
        rkey = self._redis_partition_key(analyzed)
        try:
            raw_items = self._redis.lrange(rkey, 0, self._redis_cap - 1)
            if not raw_items:
                return None
            parsed = [json.loads(item) for item in raw_items if item]
            matched = self.match_serialized_entries(vector, parsed)
            if matched is not None:
                super().put(matched.query, vector, analyzed, matched, now=now)
            return matched
        except (redis.RedisError, ValueError, KeyError, TypeError):
            logger.warning("Distributed semantic cache lookup degraded to L1", exc_info=True)
            return None

    def put(
        self,
        canonical_key: str,
        vector: Sequence[float],
        analyzed: AnalyzedQuery | None,
        answer: Answer,
        now: float | None = None,
    ) -> None:
        """Persist entry into L1 RAM partition plus bounded L2 Redis partition list."""
        super().put(canonical_key, vector, analyzed, answer, now=now)
        if self._redis is None or not self.enabled:
            return
        entry = self.serialize_entry(canonical_key, vector, answer)
        if entry is None:
            return
        rkey = self._redis_partition_key(analyzed)
        payload = json.dumps(entry, ensure_ascii=False)
        try:
            pipe = self._redis.pipeline(transaction=False)
            pipe.lpush(rkey, payload)
            pipe.ltrim(rkey, 0, self._redis_cap - 1)
            pipe.expire(rkey, self._redis_ttl)
            pipe.execute()
        except redis.RedisError:
            logger.warning("Distributed semantic cache write degraded to L1", exc_info=True)
