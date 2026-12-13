"""Abstract driving port contracts invoked by inbound HTTP or CLI adapters."""

from collections.abc import Iterator
from typing import Protocol

from traffic_law_qa.domain.entities import Answer, ChatMessage, ChatSession, RetrievalResult
from traffic_law_qa.domain.value_objects import LegalSource, Page


class QueryUseCasePort(Protocol):
    """Inbound contract executing end-to-end legal question answering."""

    def execute(self, query: str, *, use_cache: bool = True) -> Answer: ...

    def execute_stream(
        self,
        query: str,
        *,
        use_cache: bool = True,
    ) -> Iterator[dict[str, object]]: ...


class ChatUseCasePort(Protocol):
    """Inbound contract managing authenticated user chat sessions."""

    def create_session(self, user_id: str, title: str | None = None) -> ChatSession: ...

    def list_sessions(self, user_id: str) -> list[ChatSession]: ...

    def page_sessions(
        self,
        user_id: str,
        limit: int = 30,
        cursor: str | None = None,
    ) -> Page[ChatSession]: ...

    def rename_session(self, user_id: str, session_id: str, title: str) -> ChatSession: ...

    def delete_session(self, user_id: str, session_id: str) -> None: ...

    def list_messages(self, user_id: str, session_id: str) -> list[ChatMessage]: ...

    def page_messages(
        self,
        user_id: str,
        session_id: str,
        limit: int = 50,
        cursor: str | None = None,
    ) -> Page[ChatMessage]: ...

    def send_message(
        self,
        user_id: str,
        session_id: str,
        query: str,
        idempotency_key: str | None = None,
    ) -> Answer: ...


class RetrievalUseCasePort(Protocol):
    """Inbound contract executing hybrid document retrieval."""

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        source: LegalSource | None = None,
    ) -> RetrievalResult: ...

    def count_indexed_points(self) -> int | None: ...
