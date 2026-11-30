"""SQLite chat repository adapter enforcing user-scoped SQL constraints."""

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from traffic_law_qa.domain.cursor_codec import CursorCodec
from traffic_law_qa.domain.entities import ChatMessage, ChatSession, NewChatMessage
from traffic_law_qa.domain.exceptions import DependencyUnavailableError
from traffic_law_qa.domain.value_objects import Page


class SqliteChatRepository:
    """Persists chat sessions in SQLite for local or single-instance deployments."""

    def __init__(self, db_path: Path, schema_path: Path, timeout_seconds: float = 5.0) -> None:
        self._path = db_path
        self._schema_path = schema_path
        self._timeout = timeout_seconds

    @staticmethod
    def _utc_now() -> str:
        return datetime.now(UTC).isoformat(timespec="microseconds")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        try:
            conn = sqlite3.connect(self._path, timeout=self._timeout)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
        except sqlite3.Error as exc:
            raise DependencyUnavailableError("SQLite storage unavailable") from exc
        try:
            with conn:
                yield conn
        except sqlite3.Error as exc:
            raise DependencyUnavailableError("SQLite query execution failed") from exc
        finally:
            conn.close()

    def initialize(self) -> None:
        """Ensure parent directory exists before executing DDL schema."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        ddl = self._schema_path.read_text(encoding="utf-8")
        with self._connect() as conn:
            conn.executescript(ddl)

    def create_session(self, user_id: str, title: str) -> ChatSession:
        """Insert a new session row owned by user_id."""
        now = self._utc_now()
        session = ChatSession(
            id=uuid4().hex,
            user_id=user_id,
            title=title,
            created_at=now,
            updated_at=now,
        )
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO chat_sessions (id,user_id,title,created_at,updated_at) "
                "VALUES (?,?,?,?,?)",
                (session.id, user_id, title, now, now),
            )
        return session

    def list_sessions(self, user_id: str) -> list[ChatSession]:
        """Return up to 100 most recently updated sessions for user_id."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id,title,created_at,updated_at FROM chat_sessions "
                "WHERE user_id=? ORDER BY updated_at DESC,id DESC LIMIT 100",
                (user_id,),
            ).fetchall()
        return [
            ChatSession(
                id=str(row["id"]),
                user_id=user_id,
                title=str(row["title"]),
                created_at=str(row["created_at"]),
                updated_at=str(row["updated_at"]),
            )
            for row in rows
        ]

    def page_sessions(
        self,
        user_id: str,
        limit: int,
        cursor: str | None = None,
    ) -> Page[ChatSession]:
        """Return keyset-paginated sessions owned by user_id."""
        params: list[Any] = [user_id]
        where = "user_id=?"
        if cursor:
            ts, sid = CursorCodec.decode(cursor, "sessions")
            where += " AND (updated_at < ? OR (updated_at = ? AND id < ?))"
            params.extend([ts, ts, sid])
        params.append(limit + 1)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT id,title,created_at,updated_at FROM chat_sessions WHERE {where} "
                "ORDER BY updated_at DESC,id DESC LIMIT ?",
                params,
            ).fetchall()
        visible = rows[:limit]
        next_cursor = (
            CursorCodec.encode("sessions", str(visible[-1]["updated_at"]), str(visible[-1]["id"]))
            if len(rows) > limit
            else None
        )
        items = tuple(
            ChatSession(
                id=str(row["id"]),
                user_id=user_id,
                title=str(row["title"]),
                created_at=str(row["created_at"]),
                updated_at=str(row["updated_at"]),
            )
            for row in visible
        )
        return Page(items=items, next_cursor=next_cursor)

    def owns_session(self, user_id: str, session_id: str) -> bool:
        """Verify session ownership for user_id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM chat_sessions WHERE id=? AND user_id=?",
                (session_id, user_id),
            ).fetchone()
        return row is not None

    def rename_session(self, user_id: str, session_id: str, title: str) -> bool:
        """Update session title when owned by user_id."""
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE chat_sessions SET title=?, updated_at=? WHERE id=? AND user_id=?",
                (title, self._utc_now(), session_id, user_id),
            )
        return cur.rowcount == 1

    def delete_session(self, user_id: str, session_id: str) -> bool:
        """Delete session cascading messages when owned by user_id."""
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM chat_sessions WHERE id=? AND user_id=?",
                (session_id, user_id),
            )
        return cur.rowcount == 1

    def list_messages(self, user_id: str, session_id: str) -> list[ChatMessage] | None:
        """Fetch chronological messages for a caller-owned session."""
        with self._connect() as conn:
            owner = conn.execute(
                "SELECT 1 FROM chat_sessions WHERE id=? AND user_id=?",
                (session_id, user_id),
            ).fetchone()
            if owner is None:
                return None
            rows = conn.execute(
                "SELECT id,role,content,citations,created_at,sequence FROM "
                "(SELECT id,role,content,citations,created_at,rowid AS sequence FROM chat_messages "
                "WHERE session_id=? AND user_id=? ORDER BY created_at DESC,rowid DESC LIMIT 500) "
                "ORDER BY created_at,sequence",
                (session_id, user_id),
            ).fetchall()
        return [
            ChatMessage(
                id=str(row["id"]),
                session_id=session_id,
                user_id=user_id,
                role=row["role"],
                content=str(row["content"]),
                citations=tuple(json.loads(str(row["citations"]))),
                created_at=str(row["created_at"]),
                sequence=int(row["sequence"]),
            )
            for row in rows
        ]

    def page_messages(
        self,
        user_id: str,
        session_id: str,
        limit: int,
        cursor: str | None = None,
    ) -> Page[ChatMessage] | None:
        """Return keyset-paginated messages for a caller-owned session."""
        params: list[Any] = [session_id, user_id]
        where = "session_id=? AND user_id=?"
        if cursor:
            ts, seq = CursorCodec.decode(cursor, "messages")
            where += " AND (created_at < ? OR (created_at = ? AND rowid < ?))"
            params.extend([ts, ts, seq])
        params.append(limit + 1)
        with self._connect() as conn:
            if (
                conn.execute(
                    "SELECT 1 FROM chat_sessions WHERE id=? AND user_id=?",
                    (session_id, user_id),
                ).fetchone()
                is None
            ):
                return None
            rows = conn.execute(
                f"SELECT id,role,content,citations,created_at,rowid AS sequence "
                f"FROM chat_messages WHERE {where} ORDER BY created_at DESC,rowid DESC LIMIT ?",
                params,
            ).fetchall()
        visible = rows[:limit]
        next_cursor = (
            CursorCodec.encode(
                "messages", str(visible[-1]["created_at"]), int(visible[-1]["sequence"])
            )
            if len(rows) > limit
            else None
        )
        items = tuple(
            ChatMessage(
                id=str(row["id"]),
                session_id=session_id,
                user_id=user_id,
                role=row["role"],
                content=str(row["content"]),
                citations=tuple(json.loads(str(row["citations"]))),
                created_at=str(row["created_at"]),
                sequence=int(row["sequence"]),
            )
            for row in reversed(visible)
        )
        return Page(items=items, next_cursor=next_cursor)

    def append_exchange(
        self,
        user_id: str,
        session_id: str,
        messages: Sequence[NewChatMessage],
    ) -> bool:
        """Atomically append user-assistant message exchange updating session timestamp."""
        with self._connect() as conn:
            owner = conn.execute(
                "SELECT 1 FROM chat_sessions WHERE id=? AND user_id=?",
                (session_id, user_id),
            ).fetchone()
            if owner is None:
                return False
            now = self._utc_now()
            conn.executemany(
                "INSERT INTO chat_messages "
                "(id,session_id,user_id,role,content,citations,created_at) "
                "VALUES (?,?,?,?,?,?,?)",
                [
                    (
                        uuid4().hex,
                        session_id,
                        user_id,
                        msg.role,
                        msg.content,
                        json.dumps(list(msg.citations), ensure_ascii=False),
                        now,
                    )
                    for msg in messages
                ],
            )
            conn.execute(
                "UPDATE chat_sessions SET updated_at=? WHERE id=? AND user_id=?",
                (now, session_id, user_id),
            )
        return True
