"""Singleflight request coalescer eliminating duplicate concurrent cache-miss work."""

from collections.abc import Callable
from threading import Event, Lock
from typing import Generic, TypeVar

TResult = TypeVar("TResult")


class _InFlightCall(Generic[TResult]):
    def __init__(self) -> None:
        self.done = Event()
        self.result: TResult | None = None
        self.error: BaseException | None = None


class SingleflightCoalescer(Generic[TResult]):
    """Deduplicates concurrent identical in-flight computations with bounded wait."""

    def __init__(self, wait_timeout_seconds: float = 35.0, enabled: bool = True) -> None:
        self._timeout = max(0.1, wait_timeout_seconds)
        self._enabled = enabled
        self._lock = Lock()
        self._calls: dict[str, _InFlightCall[TResult]] = {}

    def do(self, key: str, fn: Callable[[], TResult]) -> tuple[TResult, bool]:
        """Execute fn once per key across concurrent callers returning (result, shared)."""
        if not self._enabled:
            return fn(), False

        with self._lock:
            existing = self._calls.get(key)
            if existing is not None:
                is_leader = False
                flight = existing
            else:
                is_leader = True
                flight = _InFlightCall()
                self._calls[key] = flight

        if not is_leader:
            signaled = flight.done.wait(timeout=self._timeout)
            if not signaled:
                return fn(), False
            if flight.error is not None:
                raise flight.error
            assert flight.result is not None
            return flight.result, True

        try:
            flight.result = fn()
            return flight.result, False
        except BaseException as exc:
            flight.error = exc
            raise
        finally:
            with self._lock:
                self._calls.pop(key, None)
            flight.done.set()
