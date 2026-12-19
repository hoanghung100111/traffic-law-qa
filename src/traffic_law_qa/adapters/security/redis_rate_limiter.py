"""Distributed Redis sliding-window rate limiter with local fallback on outage."""

import logging
import math
import time
import uuid
from typing import Any

import redis

from traffic_law_qa.adapters.security.sliding_window_rate_limiter import SlidingWindowRateLimiter
from traffic_law_qa.domain.value_objects import RateLimitDecision

logger = logging.getLogger(__name__)


class RedisSlidingWindowRateLimiter:
    """Enforces cluster-wide request quotas in Redis falling back to local memory."""

    def __init__(
        self,
        redis_client: Any,
        fallback: SlidingWindowRateLimiter | None = None,
        enabled: bool = True,
    ) -> None:
        self._redis = redis_client
        self._fallback = fallback or SlidingWindowRateLimiter(enabled=enabled)
        self._enabled = enabled

    def allow_request(
        self,
        key: str,
        limit: int,
        window_seconds: int,
    ) -> RateLimitDecision:
        """Atomically evaluate sliding-window quota across stateless Cloud Run replicas."""
        if not self._enabled:
            return RateLimitDecision(allowed=True, remaining=limit, retry_after_seconds=0)
        now = time.time()
        cutoff = now - window_seconds
        rkey = f"rl:sw:{key}"
        member = f"{now:.6f}:{uuid.uuid4().hex[:8]}"
        try:
            pipe = self._redis.pipeline(transaction=True)
            pipe.zremrangebyscore(rkey, "-inf", cutoff)
            pipe.zcard(rkey)
            pipe.zrange(rkey, 0, 0, withscores=True)
            _, count, oldest = pipe.execute()
            current_count = int(count)
            if current_count >= limit:
                oldest_ts = float(oldest[0][1]) if oldest else now
                retry_after = max(1, math.ceil(oldest_ts + window_seconds - now))
                return RateLimitDecision(
                    allowed=False,
                    remaining=0,
                    retry_after_seconds=retry_after,
                )
            write_pipe = self._redis.pipeline(transaction=False)
            write_pipe.zadd(rkey, {member: now})
            write_pipe.expire(rkey, window_seconds + 2)
            write_pipe.execute()
            return RateLimitDecision(
                allowed=True,
                remaining=max(0, limit - (current_count + 1)),
                retry_after_seconds=0,
            )
        except (redis.RedisError, ValueError, TypeError, IndexError):
            logger.warning("Redis rate limiter unavailable; using local fallback", exc_info=True)
            return self._fallback.allow_request(key, limit, window_seconds)
