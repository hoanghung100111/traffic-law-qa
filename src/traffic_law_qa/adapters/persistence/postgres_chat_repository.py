"""PostgreSQL chat repository adapter designed for stateless Cloud Run instances."""

import json
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import psycopg
from psycopg.rows import dict_row

from traffic_law_qa.adapters.persistence.postgres_pool import BoundedPostgresPool
from traffic_law_qa.domain.cursor_codec import CursorCodec
from traffic_law_qa.domain.entities import ChatMessage, ChatSession, NewChatMessage
from traffic_law_qa.domain.value_objects import Page


def _default_pg_connect(dsn: str, timeout_seconds: float) -> Any:
    return psycopg.connect(
        dsn, connect_timeout=int(max(1.0, timeout_seconds)), row_factory=dict_row
    )


class PostgresChatRepository:
    """Persists chat sessions in Cloud SQL, Neon, or Supabase PostgreSQL."""

    def __init__(
        self,
        dsn: str,
        schema_path: Path,
        timeout_seconds: float = 5.0,
        connect_fn: Callable[[str, float], Any] = _default_pg_connect,
        pool_max_size: int = 10,
    ) -> None:
        self._dsn = dsn
        self._schema_path = schema_path
        self._timeout = timeout_seconds
        self._connect_fn = connect_fn
        self._pool = BoundedPostgresPool(
            dsn=dsn,
            timeout_seconds=timeout_seconds,
            connect_fn=connect_fn,
            max_size=pool_max_size,
        )

    def close(self) -> None:
        """Close underlying PostgreSQL connection pool cleanly."""
        self._pool.close()

    @staticmethod
    def _utc_now() -> str:
        return datetime.now(UTC).isoformat(timespec="microseconds")

    @contextmanager
    def _connect(self) -> Iterator[Any]:
        with self._pool.connection() as conn:
            yield conn

    def initialize(self) -> None:
        """Apply idempotent PostgreSQL DDL schema."""
        ddl = self._schema_path.read_text(encoding="utf-8")
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(ddl)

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
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO chat_sessions (id,user_id,title,created_at,updated_at) "
                "VALUES (%s,%s,%s,%s,%s)",
                (session.id, user_id, title, now, now),
            )
        return session

    def list_sessions(self, user_id: str) -> list[ChatSession]:
        """List recent sessions owned by user_id."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT id,title,created_at,updated_at FROM chat_sessions "
                "WHERE user_id=%s ORDER BY updated_at DESC,id DESC LIMIT 100",
                (user_id,),
            )
            rows = cur.fetchall()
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
        where = "user_id=%s"
        if cursor:
            ts, sid = CursorCodec.decode(cursor, "sessions")
            where += " AND (updated_at < %s OR (updated_at = %s AND id < %s))"
            params.extend([ts, ts, sid])
        params.append(limit + 1)
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT id,title,created_at,updated_at FROM chat_sessions WHERE {where} "
                "ORDER BY updated_at DESC,id DESC LIMIT %s",
                params,
            )
            rows = cur.fetchall()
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
        """Check whether session_id belongs to user_id."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM chat_sessions WHERE id=%s AND user_id=%s",
                (session_id, user_id),
            )
            return cur.fetchone() is not None

    def rename_session(self, user_id: str, session_id: str, title: str) -> bool:
        """Rename session when owned by user_id."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "UPDATE chat_sessions SET title=%s, updated_at=%s WHERE id=%s AND user_id=%s",
                (title, self._utc_now(), session_id, user_id),
            )
            return bool(cur.rowcount == 1)

    def delete_session(self, user_id: str, session_id: str) -> bool:
        """Delete session cascading messages when owned by user_id."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "DELETE FROM chat_sessions WHERE id=%s AND user_id=%s",
                (session_id, user_id),
            )
            return bool(cur.rowcount == 1)

    def list_messages(self, user_id: str, session_id: str) -> list[ChatMessage] | None:
        """Fetch chronological messages for a caller-owned session."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM chat_sessions WHERE id=%s AND user_id=%s",
                (session_id, user_id),
            )
            if cur.fetchone() is None:
                return None
            cur.execute(
                "SELECT id,role,content,citations,created_at,sequence FROM "
                "(SELECT id,role,content,citations,created_at,sequence FROM chat_messages "
                "WHERE session_id=%s AND user_id=%s "
                "ORDER BY created_at DESC,sequence DESC LIMIT 500) sub "
                "ORDER BY created_at,sequence",
                (session_id, user_id),
            )
            rows = cur.fetchall()
        return [self._to_message(row, session_id, user_id) for row in rows]

    def page_messages(
        self,
        user_id: str,
        session_id: str,
        limit: int,
        cursor: str | None = None,
    ) -> Page[ChatMessage] | None:
        """Return keyset-paginated messages for a caller-owned session."""
        params: list[Any] = [session_id, user_id]
        where = "session_id=%s AND user_id=%s"
        if cursor:
            ts, seq = CursorCodec.decode(cursor, "messages")
            where += " AND (created_at < %s OR (created_at = %s AND sequence < %s))"
            params.extend([ts, ts, seq])
        params.append(limit + 1)
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM chat_sessions WHERE id=%s AND user_id=%s",
                (session_id, user_id),
            )
            if cur.fetchone() is None:
                return None
            cur.execute(
                f"SELECT id,role,content,citations,created_at,sequence "
                f"FROM chat_messages WHERE {where} ORDER BY created_at DESC,sequence DESC LIMIT %s",
                params,
            )
            rows = cur.fetchall()
        visible = rows[:limit]
        next_cursor = (
            CursorCodec.encode(
                "messages", str(visible[-1]["created_at"]), int(visible[-1]["sequence"])
            )
            if len(rows) > limit
            else None
        )
        items = tuple(self._to_message(row, session_id, user_id) for row in reversed(visible))
        return Page(items=items, next_cursor=next_cursor)

    def append_exchange(
        self,
        user_id: str,
        session_id: str,
        messages: Sequence[NewChatMessage],
    ) -> bool:
        """Atomically append user-assistant message exchange in one transaction."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM chat_sessions WHERE id=%s AND user_id=%s",
                (session_id, user_id),
            )
            if cur.fetchone() is None:
                return False
            now = self._utc_now()
            cur.executemany(
                "INSERT INTO chat_messages "
                "(id,session_id,user_id,role,content,citations,created_at) "
                "VALUES (%s,%s,%s,%s,%s,%s::jsonb,%s)",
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
            cur.execute(
                "UPDATE chat_sessions SET updated_at=%s WHERE id=%s AND user_id=%s",
                (now, session_id, user_id),
            )
        return True

    @staticmethod
    def _to_message(row: dict[str, Any], session_id: str, user_id: str) -> ChatMessage:
        raw_citations = row["citations"]
        citations = (
            tuple(json.loads(raw_citations))
            if isinstance(raw_citations, str)
            else tuple(raw_citations or ())
        )
        return ChatMessage(
            id=str(row["id"]),
            session_id=session_id,
            user_id=user_id,
            role=row["role"],
            content=str(row["content"]),
            citations=citations,
            created_at=str(row["created_at"]),
            sequence=int(row["sequence"]),
        )
