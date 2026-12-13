"""Application use case enforcing user ownership plus idempotent chat persistence."""

import time
from collections import OrderedDict
from threading import Lock

from traffic_law_qa.application.answer_query import AnswerQueryUseCase
from traffic_law_qa.domain.entities import Answer, ChatMessage, ChatSession, NewChatMessage
from traffic_law_qa.domain.exceptions import NotFoundError, ValidationError
from traffic_law_qa.domain.value_objects import Page
from traffic_law_qa.ports.chat_port import ChatRepositoryPort


class ManageChatUseCase:
    """Manages authenticated user chat sessions with BOLA checks plus retry idempotency."""

    def __init__(
        self,
        repository: ChatRepositoryPort,
        answer_use_case: AnswerQueryUseCase,
        default_title: str,
        idempotency_ttl_seconds: int = 600,
        max_idempotency_entries: int = 1024,
    ) -> None:
        self._repo = repository
        self._answer_uc = answer_use_case
        self._default_title = default_title
        self._idem_ttl = idempotency_ttl_seconds
        self._idem_max = max(16, max_idempotency_entries)
        self._idem_lock = Lock()
        self._idem_cache: OrderedDict[str, tuple[float, Answer]] = OrderedDict()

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

    def send_message(
        self,
        user_id: str,
        session_id: str,
        query: str,
        idempotency_key: str | None = None,
    ) -> Answer:
        """Verify ownership, deduplicate retries, compute legal answer, persist exchange."""
        if not self._repo.owns_session(user_id, session_id):
            raise NotFoundError("Session not found")
        cleaned = query.strip()
        if not cleaned:
            raise ValidationError("Query cannot be empty")
        scoped_idem: str | None = None
        if idempotency_key and idempotency_key.strip():
            raw_idem = idempotency_key.strip()
            if len(raw_idem) > 128:
                raise ValidationError("Idempotency-Key exceeds maximum length")
            scoped_idem = f"{user_id}:{session_id}:{raw_idem}"
            prior = self._lookup_idempotent(scoped_idem)
            if prior is not None:
                return prior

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
        if scoped_idem is not None:
            self._store_idempotent(scoped_idem, answer)
        return answer

    def _lookup_idempotent(self, scoped_key: str) -> Answer | None:
        now = time.monotonic()
        with self._idem_lock:
            entry = self._idem_cache.get(scoped_key)
            if entry is None:
                return None
            exp, ans = entry
            if now >= exp:
                del self._idem_cache[scoped_key]
                return None
            self._idem_cache.move_to_end(scoped_key)
            return ans

    def _store_idempotent(self, scoped_key: str, answer: Answer) -> None:
        with self._idem_lock:
            self._idem_cache[scoped_key] = (time.monotonic() + self._idem_ttl, answer)
            self._idem_cache.move_to_end(scoped_key)
            while len(self._idem_cache) > self._idem_max:
                self._idem_cache.popitem(last=False)
