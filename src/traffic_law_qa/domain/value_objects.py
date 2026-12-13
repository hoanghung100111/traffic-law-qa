"""Immutable domain value objects representing legal classifications, vectors, metrics."""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Generic, TypeVar

TItem = TypeVar("TItem")


class QueryClass(StrEnum):
    """Supported legal intent routing categories."""

    OUT_OF_SCOPE = "out_of_scope"
    SIMPLE_LEGAL = "simple_legal"
    COMPLEX_LEGAL = "complex_legal"


class QueryDifficulty(StrEnum):
    """Estimated reasoning difficulty of an in-scope question."""

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class LegalSource(StrEnum):
    """Supported Vietnamese traffic-law document categories."""

    NGHI_DINH = "nghi_dinh"
    LUAT = "luat"
    ALL = "all"


@dataclass(frozen=True)
class SparseQuery:
    """Sparse lexical vector representation with non-negative term indices."""

    indices: tuple[int, ...]
    values: tuple[float, ...]


@dataclass(frozen=True)
class StageTimings:
    """Per-stage latency measurements in milliseconds for observability."""

    cache_ms: float = 0.0
    classify_ms: float = 0.0
    retrieve_ms: float = 0.0
    generate_ms: float = 0.0
    total_ms: float = 0.0
    ttft_ms: float = 0.0
    tpot_ms: float = 0.0
    output_tokens: int = 0


@dataclass(frozen=True)
class RateLimitDecision:
    """Result of evaluating a sliding-window quota check."""

    allowed: bool
    remaining: int
    retry_after_seconds: int = 0


@dataclass(frozen=True)
class Page(Generic[TItem]):
    """Cursor-paginated slice of domain items."""

    items: tuple[TItem, ...]
    next_cursor: str | None = None


@dataclass(frozen=True)
class EvalCaseSpec:
    """Ground-truth benchmark specification for a single legal question."""

    case_id: str
    query: str
    expected_path: str
    expected_chunk_ids: tuple[str, ...] = ()
    expected_dieu: tuple[int, ...] = ()
    expected_so_hieu: str = ""
    expected_phat_tu: int | None = None
    expected_phat_den: int | None = None
    expected_points_deducted: int | None = None
    expected_abstain: bool = False
    category: str = "general"


@dataclass(frozen=True)
class RetrievalMetrics:
    """Standard Information Retrieval metrics computed at rank cutoff k."""

    hit_at_1: float
    recall_at_k: float
    mrr_at_k: float
    ndcg_at_k: float


@dataclass(frozen=True)
class EvalCaseOutcome:
    """Scored evaluation outcome for a single benchmark question."""

    case_id: str
    query: str
    expected_path: str
    actual_path: str
    cache_hit: bool
    path_correct: bool
    dieu_found: bool
    so_hieu_found: bool
    phat_in_range: bool
    score: float


@dataclass(frozen=True)
class LatencySummary:
    """Aggregated tail-latency report excluding sensitive user content."""

    requests: int
    concurrency: int
    successes: int
    errors: int
    duration_seconds: float
    p50_ms: float | None = None
    p95_ms: float | None = None
    p99_ms: float | None = None
    stage_averages_ms: dict[str, float] = field(default_factory=dict)
