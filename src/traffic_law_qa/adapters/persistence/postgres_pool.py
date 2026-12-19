"""Bounded thread-safe PostgreSQL connection pool avoiding per-query TCP handshakes."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from queue import Empty, Full, LifoQueue
from threading import Lock
from typing import Any

import psycopg

from traffic_law_qa.domain.exceptions import DependencyUnavailableError


class BoundedPostgresPool:
    """Maintains reusable psycopg connections capped by max_size with clean shutdown."""

    def __init__(
        self,
        dsn: str,
        timeout_seconds: float,
        connect_fn: Callable[[str, float], Any],
        max_size: int = 10,
    ) -> None:
        self._dsn = dsn
        self._timeout = timeout_seconds
        self._connect_fn = connect_fn
        self._max_size = max(1, max_size)
        self._idle: LifoQueue[Any] = LifoQueue(maxsize=self._max_size)
        self._lock = Lock()
        self._created = 0
        self._closed = False

    @contextmanager
    def connection(self) -> Iterator[Any]:
        """Borrow a healthy connection or dial one within bounded pool capacity."""
        conn = self._acquire()
        discard = False
        try:
            with conn:
                yield conn
        except psycopg.Error as exc:
            discard = True
            raise DependencyUnavailableError("PostgreSQL query failed") from exc
        finally:
            self._release(conn, discard=discard)

    def close(self) -> None:
        """Close all pooled idle PostgreSQL connections on application shutdown."""
        with self._lock:
            self._closed = True
        while True:
            try:
                conn = self._idle.get_nowait()
            except Empty:
                break
            self._safe_close(conn)

    def _acquire(self) -> Any:
        while True:
            try:
                candidate = self._idle.get_nowait()
            except Empty:
                break
            if not getattr(candidate, "closed", False) and not getattr(candidate, "broken", False):
                return candidate
            with self._lock:
                self._created = max(0, self._created - 1)
            self._safe_close(candidate)

        should_create = False
        with self._lock:
            if not self._closed and self._created < self._max_size:
                self._created += 1
                should_create = True

        if should_create:
            try:
                return self._connect_fn(self._dsn, self._timeout)
            except psycopg.Error as exc:
                with self._lock:
                    self._created = max(0, self._created - 1)
                raise DependencyUnavailableError("PostgreSQL connection failed") from exc

        try:
            borrowed = self._idle.get(timeout=max(0.5, self._timeout))
            if not getattr(borrowed, "closed", False):
                return borrowed
        except Empty as exc:
            raise DependencyUnavailableError("PostgreSQL connection pool exhausted") from exc
        try:
            return self._connect_fn(self._dsn, self._timeout)
        except psycopg.Error as exc:
            raise DependencyUnavailableError("PostgreSQL connection failed") from exc

    def _release(self, conn: Any, *, discard: bool) -> None:
        is_bad = (
            discard
            or self._closed
            or bool(getattr(conn, "closed", False))
            or bool(getattr(conn, "broken", False))
        )
        if not is_bad:
            try:
                self._idle.put_nowait(conn)
                return
            except Full:
                pass
        with self._lock:
            self._created = max(0, self._created - 1)
        self._safe_close(conn)

    @staticmethod
    def _safe_close(conn: Any) -> None:
        close_fn = getattr(conn, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:  # noqa: BLE001
                return
