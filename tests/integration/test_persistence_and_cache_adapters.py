"""Integration tests for SQLite, PostgreSQL, Redis, memory cache, corpus adapters."""

from pathlib import Path
from typing import Any

import redis

from traffic_law_qa.adapters.cache.memory_cache_adapter import MemoryCacheAdapter
from traffic_law_qa.adapters.cache.redis_cache_adapter import RedisCacheAdapter
from traffic_law_qa.adapters.persistence.jsonl_corpus_loader import JsonlCorpusLoader
from traffic_law_qa.adapters.persistence.postgres_chat_repository import PostgresChatRepository
from traffic_law_qa.adapters.persistence.sqlite_chat_repository import SqliteChatRepository
from traffic_law_qa.domain.entities import Answer, NewChatMessage
from traffic_law_qa.domain.value_objects import QueryClass


def test_sqlite_chat_repository_crud_pagination_and_isolation(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    schema_path = root / "configs" / "sql" / "sqlite_chat_schema.sql"
    repo = SqliteChatRepository(db_path=tmp_path / "chat.sqlite3", schema_path=schema_path)
    repo.initialize()

    s1 = repo.create_session("google:u1", "Phiên 1")
    s2 = repo.create_session("google:u1", "Phiên 2")
    assert len(s1.id) == 32
    assert repo.owns_session("google:u1", s1.id) is True
    assert repo.owns_session("google:u2", s1.id) is False

    page1 = repo.page_sessions("google:u1", limit=1)
    assert len(page1.items) == 1
    assert page1.next_cursor is not None
    page2 = repo.page_sessions("google:u1", limit=1, cursor=page1.next_cursor)
    assert len(page2.items) == 1
    assert {page1.items[0].id, page2.items[0].id} == {s1.id, s2.id}

    assert repo.append_exchange(
        "google:u1",
        s1.id,
        (
            NewChatMessage(role="user", content="Hỏi", citations=()),
            NewChatMessage(role="assistant", content="Đáp", citations=("Điều 7 — 168/2024/NĐ-CP",)),
        ),
    )
    assert repo.list_messages("google:u2", s1.id) is None
    msgs = repo.list_messages("google:u1", s1.id)
    assert msgs is not None and len(msgs) == 2
    assert msgs[1].citations == ("Điều 7 — 168/2024/NĐ-CP",)

    msg_page = repo.page_messages("google:u1", s1.id, limit=1)
    assert msg_page is not None and len(msg_page.items) == 1 and msg_page.next_cursor is not None
    msg_page2 = repo.page_messages("google:u1", s1.id, limit=1, cursor=msg_page.next_cursor)
    assert msg_page2 is not None and len(msg_page2.items) == 1

    assert repo.rename_session("google:u2", s1.id, "Hack") is False
    assert repo.rename_session("google:u1", s1.id, "Đổi tên") is True
    assert repo.delete_session("google:u2", s1.id) is False
    assert repo.delete_session("google:u1", s1.id) is True


def test_postgres_chat_repository_executes_parameterized_queries(tmp_path: Path) -> None:
    executed: list[tuple[str, Any]] = []

    class FakeCursor:
        def __init__(self) -> None:
            self.rowcount = 1
            self._rows: list[dict[str, Any]] = []

        def execute(self, sql: str, params: Any = None) -> None:
            executed.append((sql, params))
            if "SELECT 1 FROM chat_sessions" in sql:
                self._rows = [{"ok": 1}]
            elif "FROM chat_sessions" in sql:
                self._rows = [
                    {
                        "id": "b" * 32,
                        "title": "PG Session",
                        "created_at": "2026-11-30T00:00:00+00:00",
                        "updated_at": "2026-11-30T00:00:00+00:00",
                    }
                ]
            else:
                self._rows = []

        def fetchone(self) -> dict[str, Any] | None:
            return self._rows[0] if self._rows else None

        def fetchall(self) -> list[dict[str, Any]]:
            return list(self._rows)

        def executemany(self, sql: str, seq: Any) -> None:
            executed.append((sql, list(seq)))

        def __enter__(self) -> "FakeCursor":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    class FakeConn:
        def cursor(self) -> FakeCursor:
            return FakeCursor()

        def commit(self) -> None:
            return None

        def close(self) -> None:
            return None

        def __enter__(self) -> "FakeConn":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    schema_file = tmp_path / "pg.sql"
    schema_file.write_text("CREATE TABLE IF NOT EXISTS t(id INT);", encoding="utf-8")
    repo = PostgresChatRepository(
        dsn="postgresql://u:p@localhost:5432/db",
        schema_path=schema_file,
        connect_fn=lambda dsn, timeout: FakeConn(),
    )
    repo.initialize()
    created = repo.create_session("google:u1", "PG")
    assert len(created.id) == 32
    sessions = repo.list_sessions("google:u1")
    assert len(sessions) == 1
    assert repo.page_sessions("google:u1", limit=5).items[0].title == "PG Session"
    assert repo.owns_session("google:u1", created.id) is True
    assert repo.rename_session("google:u1", created.id, "Renamed") is True
    assert repo.list_messages("google:u1", created.id) == []
    msg_page = repo.page_messages("google:u1", created.id, limit=5)
    assert msg_page is not None and msg_page.items == ()
    assert (
        repo.append_exchange(
            "google:u1",
            created.id,
            (NewChatMessage(role="user", content="Hi", citations=()),),
        )
        is True
    )
    assert repo.delete_session("google:u1", created.id) is True
    assert any("INSERT INTO chat_sessions" in sql for sql, _ in executed)


def test_memory_and_redis_cache_fail_open_semantics() -> None:
    mem = MemoryCacheAdapter(version="v1", ttl_seconds=60)
    ans = Answer(
        query="q",
        answer="a",
        query_class=QueryClass.SIMPLE_LEGAL,
        citations=("Điều 1 — Luật",),
    )
    mem.put("q", ans)
    loaded = mem.get("q")
    assert loaded is not None and loaded.answer == "a"

    class BrokenRedis:
        def get(self, key: str) -> str | None:
            raise redis.ConnectionError("redis unreachable")

        def setex(self, key: str, ttl: int, value: str) -> None:
            raise redis.ConnectionError("redis unreachable")

    resilient = RedisCacheAdapter(client=BrokenRedis(), version="v1", ttl_seconds=60)
    assert resilient.get("q") is None
    resilient.put("q", ans)


def test_jsonl_corpus_loader_streams_real_corpus_files() -> None:
    root = Path(__file__).resolve().parents[2]
    loader = JsonlCorpusLoader(
        law_path=root / "data" / "all_chunks_final.jsonl",
        decree_path=root / "data" / "nd168_chunks_v5.jsonl",
    )
    chunks = loader.load_all()
    assert len(chunks) > 100
    manifest = loader.build_manifest(
        embedding_model="AITeamVN/Vietnamese_Embedding",
        max_length=512,
        model_revision="main",
        config_bytes=b"sample",
    )
    assert manifest["schema_version"] == 1
    assert len(manifest["files"]) == 2
