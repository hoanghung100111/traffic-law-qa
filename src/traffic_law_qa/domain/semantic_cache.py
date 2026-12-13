"""Pure domain entity-guarded semantic cache preventing statutory bracket collisions."""

import math
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from threading import Lock
from typing import Any

from traffic_law_qa.domain.entities import Answer
from traffic_law_qa.domain.legal_query_analyzer import AnalyzedQuery
from traffic_law_qa.domain.value_objects import QueryClass, QueryDifficulty


@dataclass(frozen=True)
class _SemanticEntry:
    vector: tuple[float, ...]
    answer: Answer
    expires_at: float


class GuardedSemanticCache:
    """Partitions semantic cache entries by statutory entities plus numeric tiers."""

    def __init__(
        self,
        *,
        version: str = "v1",
        similarity_threshold: float = 0.93,
        ttl_seconds: int = 86400,
        max_entries_per_partition: int = 128,
        max_partitions: int = 1024,
        enabled: bool = True,
    ) -> None:
        self._version = version
        self._threshold = similarity_threshold
        self._ttl = ttl_seconds
        self._max_per_part = max(1, max_entries_per_partition)
        self._max_partitions = max(1, max_partitions)
        self._enabled = enabled
        self._lock = Lock()
        self._partitions: OrderedDict[str, OrderedDict[str, _SemanticEntry]] = OrderedDict()

    @property
    def enabled(self) -> bool:
        """Return True when semantic caching is active."""
        return self._enabled

    @property
    def version(self) -> str:
        """Return cache version namespace prefix."""
        return self._version

    @staticmethod
    def build_partition_key(version: str, analyzed: AnalyzedQuery | None) -> str:
        """Create strict legal guardrail key isolating vehicles, tiers, dates, citations."""
        if analyzed is None:
            return f"{version}|raw"
        flags = ",".join(analyzed.aggravating_flags) if analyzed.aggravating_flags else "none"
        return (
            f"{version}"
            f"|veh:{analyzed.vehicle_type or 'any'}"
            f"|so:{analyzed.explicit_so_hieu or 'any'}"
            f"|d:{analyzed.explicit_dieu if analyzed.explicit_dieu is not None else 'any'}"
            f"|k:{analyzed.explicit_khoan if analyzed.explicit_khoan is not None else 'any'}"
            f"|fine:{int(analyzed.asks_fine)}"
            f"|pts:{int(analyzed.asks_point_deduction)}"
            f"|bac:{analyzed.bac_tier or 'none'}"
            f"|spd:{analyzed.speed_tier or 'none'}"
            f"|cc:{analyzed.engine_cc_tier or 'none'}"
            f"|tmp:{analyzed.temporal_marker or 'current'}"
            f"|agg:{flags}"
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
                self._partitions.move_to_end(pkey)
            elif not bucket:
                del self._partitions[pkey]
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
            self._partitions.move_to_end(pkey)
            while len(self._partitions) > self._max_partitions:
                self._partitions.popitem(last=False)
            bucket[canonical_key] = _SemanticEntry(
                vector=norm_vec,
                answer=answer,
                expires_at=ts + self._ttl,
            )
            bucket.move_to_end(canonical_key)
            while len(bucket) > self._max_per_part:
                bucket.popitem(last=False)

    def match_serialized_entries(
        self,
        vector: Sequence[float],
        entries: Sequence[dict[str, Any]],
    ) -> Answer | None:
        """Evaluate cosine threshold over externalized Redis partition entries."""
        if not self._enabled or not vector or not entries:
            return None
        norm_vec = self._normalize(vector)
        if norm_vec is None:
            return None
        best_payload: dict[str, Any] | None = None
        best_score = self._threshold
        for item in entries:
            raw_vec = item.get("vector")
            if not isinstance(raw_vec, list) or len(raw_vec) != len(norm_vec):
                continue
            score = sum(a * float(b) for a, b in zip(norm_vec, raw_vec, strict=True))
            if score >= best_score:
                best_score = score
                best_payload = item
        if best_payload is None:
            return None
        ans = best_payload["answer"]
        return Answer(
            query=str(ans["query"]),
            answer=str(ans["answer"]),
            query_class=QueryClass(str(ans["query_class"])),
            difficulty=QueryDifficulty(ans["difficulty"]) if ans.get("difficulty") else None,
            cache_hit=True,
            citations=tuple(str(c) for c in ans.get("citations", ())),
        )

    @classmethod
    def serialize_entry(
        cls,
        canonical_key: str,
        vector: Sequence[float],
        answer: Answer,
    ) -> dict[str, Any] | None:
        """Serialize normalized semantic entry for shared Redis partition persistence."""
        norm_vec = cls._normalize(vector)
        if norm_vec is None:
            return None
        return {
            "key": canonical_key,
            "vector": [round(v, 6) for v in norm_vec],
            "answer": {
                "query": answer.query,
                "answer": answer.answer,
                "query_class": str(answer.query_class),
                "difficulty": str(answer.difficulty) if answer.difficulty else None,
                "citations": list(answer.citations),
            },
        }

    @staticmethod
    def _normalize(vector: Sequence[float]) -> tuple[float, ...] | None:
        norm = math.sqrt(sum(v * v for v in vector))
        if not math.isfinite(norm) or norm <= 1e-12:
            return None
        return tuple(v / norm for v in vector)
