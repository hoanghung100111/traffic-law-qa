"""Abstract port contract for user-scoped chat session persistence."""

from collections.abc import Sequence
from typing import Protocol

from traffic_law_qa.domain.entities import ChatMessage, ChatSession, NewChatMessage
from traffic_law_qa.domain.value_objects import Page


class ChatRepositoryPort(Protocol):
    """Persists chat sessions isolated strictly by authenticated user ID."""

    def initialize(self) -> None: ...

    def create_session(self, user_id: str, title: str) -> ChatSession: ...

    def list_sessions(self, user_id: str) -> list[ChatSession]: ...

    def page_sessions(
        self,
        user_id: str,
        limit: int,
        cursor: str | None = None,
    ) -> Page[ChatSession]: ...

    def rename_session(self, user_id: str, session_id: str, title: str) -> bool: ...

    def delete_session(self, user_id: str, session_id: str) -> bool: ...

    def owns_session(self, user_id: str, session_id: str) -> bool: ...

    def list_messages(self, user_id: str, session_id: str) -> list[ChatMessage] | None: ...

    def page_messages(
        self,
        user_id: str,
        session_id: str,
        limit: int,
        cursor: str | None = None,
    ) -> Page[ChatMessage] | None: ...

    def append_exchange(
        self,
        user_id: str,
        session_id: str,
        messages: Sequence[NewChatMessage],
    ) -> bool: ...
