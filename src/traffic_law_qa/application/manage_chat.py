"""Application use case enforcing user ownership over chat sessions."""

from traffic_law_qa.application.answer_query import AnswerQueryUseCase
from traffic_law_qa.domain.entities import Answer, ChatMessage, ChatSession, NewChatMessage
from traffic_law_qa.domain.exceptions import NotFoundError, ValidationError
from traffic_law_qa.domain.value_objects import Page
from traffic_law_qa.ports.chat_port import ChatRepositoryPort


class ManageChatUseCase:
    """Manages authenticated user chat sessions with strict object-level authorization."""

    def __init__(
        self,
        repository: ChatRepositoryPort,
        answer_use_case: AnswerQueryUseCase,
        default_title: str,
    ) -> None:
        self._repo = repository
        self._answer_uc = answer_use_case
        self._default_title = default_title

    def create_session(self, user_id: str, title: str | None = None) -> ChatSession:
        """Create a new chat session scoped to the authenticated user."""
        cleaned = (title or "").strip() or self._default_title
        if len(cleaned) > 120:
            raise ValidationError("Session title exceeds maximum length")
        return self._repo.create_session(user_id, cleaned)

    def list_sessions(self, user_id: str) -> list[ChatSession]:
        """List recent sessions owned by the caller."""
        return self._repo.list_sessions(user_id)

    def page_sessions(
        self,
        user_id: str,
        limit: int = 30,
        cursor: str | None = None,
    ) -> Page[ChatSession]:
        """Return a keyset-paginated slice of sessions owned by the caller."""
        if not 1 <= limit <= 100:
            raise ValidationError("Invalid session page size")
        return self._repo.page_sessions(user_id, limit, cursor)

    def rename_session(self, user_id: str, session_id: str, title: str) -> ChatSession:
        """Rename a session owned by the caller or raise NotFoundError."""
        cleaned = title.strip()
        if not cleaned or len(cleaned) > 120:
            raise ValidationError("Session title cannot be blank or exceed 120 characters")
        if not self._repo.rename_session(user_id, session_id, cleaned):
            raise NotFoundError("Session not found")
        return ChatSession(
            id=session_id,
            user_id=user_id,
            title=cleaned,
            created_at="",
            updated_at="",
        )

    def delete_session(self, user_id: str, session_id: str) -> None:
        """Delete a session owned by the caller or raise NotFoundError."""
        if not self._repo.delete_session(user_id, session_id):
            raise NotFoundError("Session not found")

    def list_messages(self, user_id: str, session_id: str) -> list[ChatMessage]:
        """List messages for a caller-owned session or raise NotFoundError."""
        messages = self._repo.list_messages(user_id, session_id)
        if messages is None:
            raise NotFoundError("Session not found")
        return messages

    def page_messages(
        self,
        user_id: str,
        session_id: str,
        limit: int = 50,
        cursor: str | None = None,
    ) -> Page[ChatMessage]:
        """Return keyset-paginated messages for a caller-owned session."""
        if not 1 <= limit <= 100:
            raise ValidationError("Invalid message page size")
        result = self._repo.page_messages(user_id, session_id, limit, cursor)
        if result is None:
            raise NotFoundError("Session not found")
        return result

    def send_message(self, user_id: str, session_id: str, query: str) -> Answer:
        """Verify ownership, compute fresh legal answer, persist exchange atomically."""
        if not self._repo.owns_session(user_id, session_id):
            raise NotFoundError("Session not found")
        cleaned = query.strip()
        if not cleaned:
            raise ValidationError("Query cannot be empty")
        answer = self._answer_uc.execute(cleaned, use_cache=False)
        persisted = self._repo.append_exchange(
            user_id=user_id,
            session_id=session_id,
            messages=(
                NewChatMessage(role="user", content=cleaned, citations=()),
                NewChatMessage(
                    role="assistant",
                    content=answer.answer,
                    citations=answer.citations,
                ),
            ),
        )
        if not persisted:
            raise NotFoundError("Session not found")
        return answer
