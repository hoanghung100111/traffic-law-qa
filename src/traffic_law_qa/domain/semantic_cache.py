"""Pure domain entity-guarded semantic cache preventing cross-vehicle collisions."""

import math
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from threading import Lock

from traffic_law_qa.domain.entities import Answer
from traffic_law_qa.domain.legal_query_analyzer import AnalyzedQuery


@dataclass(frozen=True)
class _SemanticEntry:
    vector: tuple[float, ...]
    answer: Answer
    expires_at: float


class GuardedSemanticCache:
    """Partitions semantic cache entries by statutory entities before cosine matching."""

    def __init__(
        self,
        *,
        version: str = "v1",
        similarity_threshold: float = 0.93,
        ttl_seconds: int = 86400,
        max_entries_per_partition: int = 128,
        enabled: bool = True,
    ) -> None:
        self._version = version
        self._threshold = similarity_threshold
        self._ttl = ttl_seconds
        self._max_per_part = max(1, max_entries_per_partition)
        self._enabled = enabled
        self._lock = Lock()
        self._partitions: dict[str, OrderedDict[str, _SemanticEntry]] = {}

    @staticmethod
    def build_partition_key(version: str, analyzed: AnalyzedQuery | None) -> str:
        """Create strict legal guardrail key isolating vehicles, citations, intents."""
        if analyzed is None:
            return f"{version}|raw"
        return (
            f"{version}"
            f"|veh:{analyzed.vehicle_type or 'any'}"
            f"|so:{analyzed.explicit_so_hieu or 'any'}"
            f"|d:{analyzed.explicit_dieu if analyzed.explicit_dieu is not None else 'any'}"
            f"|k:{analyzed.explicit_khoan if analyzed.explicit_khoan is not None else 'any'}"
            f"|fine:{int(analyzed.asks_fine)}"
            f"|pts:{int(analyzed.asks_point_deduction)}"
        )

    def get(
        self,
        vector: Sequence[float],
        analyzed: AnalyzedQuery | None,
        now: float | None = None,
    ) -> Answer | None:
        """Return highest-cosine cached Answer inside the matching statutory partition."""
        if not self._enabled or not vector:
            return None
        norm_vec = self._normalize(vector)
        if norm_vec is None:
            return None
        ts = time.monotonic() if now is None else now
        pkey = self.build_partition_key(self._version, analyzed)

        with self._lock:
            bucket = self._partitions.get(pkey)
            if not bucket:
                return None
            expired_keys = [k for k, item in bucket.items() if item.expires_at <= ts]
            for k in expired_keys:
                del bucket[k]
            best_answer: Answer | None = None
            best_score = self._threshold
            best_key: str | None = None
            for k, item in bucket.items():
                if len(item.vector) != len(norm_vec):
                    continue
                score = sum(a * b for a, b in zip(norm_vec, item.vector, strict=True))
                if score >= best_score:
                    best_score = score
                    best_answer = item.answer
                    best_key = k
            if best_key is not None:
                bucket.move_to_end(best_key)
            return best_answer

    def put(
        self,
        canonical_key: str,
        vector: Sequence[float],
        analyzed: AnalyzedQuery | None,
        answer: Answer,
        now: float | None = None,
    ) -> None:
        """Store L2-normalized query vector under its guarded statutory partition."""
        if not self._enabled or not vector:
            return
        norm_vec = self._normalize(vector)
        if norm_vec is None:
            return
        ts = time.monotonic() if now is None else now
        pkey = self.build_partition_key(self._version, analyzed)

        with self._lock:
            bucket = self._partitions.setdefault(pkey, OrderedDict())
            bucket[canonical_key] = _SemanticEntry(
                vector=norm_vec,
                answer=answer,
                expires_at=ts + self._ttl,
            )
            bucket.move_to_end(canonical_key)
            while len(bucket) > self._max_per_part:
                bucket.popitem(last=False)

    @staticmethod
    def _normalize(vector: Sequence[float]) -> tuple[float, ...] | None:
        norm = math.sqrt(sum(v * v for v in vector))
        if not math.isfinite(norm) or norm <= 1e-12:
            return None
        return tuple(v / norm for v in vector)
