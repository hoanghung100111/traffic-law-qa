"""Pydantic HTTP request or response schemas enforcing strict boundary validation."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from traffic_law_qa.domain.value_objects import QueryDifficulty


class QueryRequestSchema(BaseModel):
    """Inbound payload for public legal question answering."""

    model_config = ConfigDict(extra="forbid")
    query: str = Field(max_length=2000)


class FeedbackRequestSchema(BaseModel):
    """Inbound payload for user answer quality feedback (thumbs up/down + optional reason)."""

    model_config = ConfigDict(extra="forbid")
    rating: Literal["up", "down"]
    reason: Literal["wrong_fine", "wrong_citation", "outdated", "incomplete", "other"] | None = None
    query_preview: str = Field(default="", max_length=200)


class QueryResponseSchema(BaseModel):
    """Outbound payload containing grounded legal answer, citations, stage latency."""

    query: str
    answer: str
    query_class: str
    difficulty: QueryDifficulty | None = None
    cache_hit: bool
    citations: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)


class SessionCreateSchema(BaseModel):
    """Inbound payload creating a user chat session."""

    model_config = ConfigDict(extra="forbid")
    title: str = Field(default="Cuộc trò chuyện mới", min_length=1, max_length=120)


class SessionRenameSchema(BaseModel):
    """Inbound payload renaming a user chat session."""

    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1, max_length=120)

    @field_validator("title")
    @classmethod
    def reject_blank_title(cls, value: str) -> str:
        """Ensure trimmed title remains non-empty."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Title cannot be blank")
        return cleaned


class ChatMessageCreateSchema(BaseModel):
    """Inbound payload submitting a message inside a chat session."""

    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=2000)


class EncodeRequestSchema(BaseModel):
    """Internal payload requesting batch dense vector encoding."""

    model_config = ConfigDict(extra="forbid")
    texts: list[str] = Field(min_length=1, max_length=64)


class EncodeResponseSchema(BaseModel):
    """Internal payload returning dense embeddings with dimension."""

    embeddings: list[list[float]]
    dim: int


class RetrieveRequestSchema(BaseModel):
    """Internal payload requesting hybrid provision retrieval."""

    model_config = ConfigDict(extra="forbid")
    query: str = Field(max_length=2000)
    top_k: int = Field(default=5, ge=1, le=50)
    source: Literal["nghi_dinh", "luat", "all"] | None = None


class AgentRunRequestSchema(BaseModel):
    """Internal payload requesting multi-step agent synthesis."""

    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=2000)
