"""Immutable domain entities representing legal chunks, answers, chat records."""

from dataclasses import dataclass, field
from typing import Any, Literal

from traffic_law_qa.domain.value_objects import (
    LegalSource,
    QueryClass,
    QueryDifficulty,
    SparseQuery,
    StageTimings,
)


@dataclass(frozen=True)
class RetrievedChunk:
    """Legal provision chunk returned from hybrid search or reranking."""

    chunk_id: str
    score: float
    loai_van_ban: str = ""
    so_hieu: str = ""
    dieu_so: int | None = None
    dieu_ten: str | None = None
    khoan_so: int | None = None
    muc_phat_tu: int | None = None
    muc_phat_den: int | None = None
    referenced_dieu: tuple[Any, ...] = ()
    text_preview: str = ""
    text: str = ""


@dataclass(frozen=True)
class RetrievalResult:
    """Outcome of executing hybrid retrieval over legal collections."""

    query: str
    source: LegalSource
    results: tuple[RetrievedChunk, ...]


@dataclass(frozen=True)
class Answer:
    """Grounded legal answer accompanied by citations, class, stage latency."""

    query: str
    answer: str
    query_class: QueryClass
    cache_hit: bool = False
    citations: tuple[str, ...] = ()
    timings: StageTimings = field(default_factory=StageTimings)
    difficulty: QueryDifficulty | None = None


@dataclass(frozen=True)
class ChatSession:
    """Authenticated user conversation session metadata."""

    id: str
    user_id: str
    title: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class ChatMessage:
    """Persisted message belonging to an authenticated chat session."""

    id: str
    session_id: str
    user_id: str
    role: Literal["user", "assistant"]
    content: str
    citations: tuple[str, ...]
    created_at: str
    sequence: int = 0


@dataclass(frozen=True)
class NewChatMessage:
    """Unpersisted chat message payload prepared for atomic exchange storage."""

    role: Literal["user", "assistant"]
    content: str
    citations: tuple[str, ...] = ()


@dataclass(frozen=True)
class CorpusChunk:
    """Normalized legal corpus chunk validated prior to vector indexing."""

    chunk_id: str
    point_id: int
    text: str
    payload: dict[str, Any]


@dataclass(frozen=True)
class IndexRecord:
    """Vectorized legal chunk ready for persistence in the search index."""

    chunk_id: str
    point_id: int
    payload: dict[str, Any]
    dense: tuple[float, ...]
    sparse: SparseQuery
