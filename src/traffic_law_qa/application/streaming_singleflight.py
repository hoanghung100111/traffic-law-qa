"""In-process async streaming singleflight coalescing concurrent SSE subscribers."""

import asyncio
import contextlib
from collections.abc import AsyncIterator, Callable
from typing import Any

_STREAM_END = object()


class _StreamBroadcast:
    """Single leader execution broadcasting SSE events to N independent async subscribers."""

    def __init__(
        self,
        stream_factory: Callable[[], AsyncIterator[dict[str, object]]],
        *,
        max_buffer_events: int = 512,
        subscriber_queue_size: int = 64,
        on_finish: Callable[[], None],
    ) -> None:
        self._factory = stream_factory
        self._max_buffer = max(16, max_buffer_events)
        self._queue_size = max(8, subscriber_queue_size)
        self._on_finish = on_finish
        self._history: list[dict[str, object]] = []
        self._subscribers: set[asyncio.Queue[object]] = set()
        self._done = False
        self._leader_task: asyncio.Task[None] | None = None

    def start(self) -> None:
        """Spawn the single leader coroutine driving upstream retrieval and LLM streaming."""
        self._leader_task = asyncio.create_task(self._run_leader())

    def subscribe(self) -> tuple[list[dict[str, object]], asyncio.Queue[object], bool]:
        """Register a follower receiving buffered replay events plus live incremental deltas."""
        q: asyncio.Queue[object] = asyncio.Queue(maxsize=self._queue_size)
        snapshot = list(self._history)
        if not self._done:
            self._subscribers.add(q)
        return snapshot, q, self._done

    def unsubscribe(self, queue: asyncio.Queue[object]) -> None:
        """Remove a disconnected subscriber; cancel leader only if zero subscribers remain."""
        self._subscribers.discard(queue)
        if not self._subscribers and not self._done and self._leader_task is not None:
            self._leader_task.cancel()

    async def _run_leader(self) -> None:
        gen: AsyncIterator[dict[str, object]] | None = None
        try:
            gen = self._factory()
            async for item in gen:
                if len(self._history) < self._max_buffer:
                    self._history.append(item)
                self._publish(item)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            err_ev: dict[str, object] = {
                "v": 1,
                "event": "error",
                "code": "stream_failure",
                "recoverable": True,
                "message": "Không thể hoàn tất luồng trả lời lúc này.",
            }
            self._publish(err_ev)
        finally:
            self._done = True
            self._publish(_STREAM_END)
            self._on_finish()
            if gen is not None:
                aclose = getattr(gen, "aclose", None)
                if callable(aclose):
                    with contextlib.suppress(Exception):
                        await aclose()

    def _publish(self, item: object) -> None:
        for q in list(self._subscribers):
            if q.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    q.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                q.put_nowait(item)


class AsyncStreamingSingleflight:
    """Coalesces concurrent identical cold SSE streams with isolated subscriber cancellation."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        max_buffer_events: int = 512,
        subscriber_queue_size: int = 64,
    ) -> None:
        self._enabled = enabled
        self._max_buffer = max_buffer_events
        self._queue_size = subscriber_queue_size
        self._active: dict[str, _StreamBroadcast] = {}

    async def subscribe_or_lead(
        self,
        key: str,
        stream_factory: Callable[[], AsyncIterator[dict[str, object]]],
        *,
        on_coalesced: Callable[[], None] | None = None,
    ) -> AsyncIterator[dict[str, object]]:
        """Join an active in-flight stream for key or launch one leader stream."""
        if not self._enabled:
            async for ev in stream_factory():
                yield ev
            return

        existing = self._active.get(key)
        is_follower = existing is not None
        if existing is None:

            def _cleanup() -> None:
                self._active.pop(key, None)

            flight = _StreamBroadcast(
                stream_factory,
                max_buffer_events=self._max_buffer,
                subscriber_queue_size=self._queue_size,
                on_finish=_cleanup,
            )
            self._active[key] = flight
            replay, queue, already_done = flight.subscribe()
            flight.start()
        else:
            flight = existing
            replay, queue, already_done = flight.subscribe()
            if on_coalesced is not None:
                on_coalesced()

        try:
            for past in replay:
                if is_follower and past.get("event") == "metadata":
                    yield {**past, "coalesced": True}
                else:
                    yield past
            if already_done:
                return
            while True:
                item: Any = await queue.get()
                if item is _STREAM_END:
                    break
                if isinstance(item, dict):
                    if is_follower and item.get("event") == "metadata":
                        yield {**item, "coalesced": True}
                    else:
                        yield item
        finally:
            flight.unsubscribe(queue)
