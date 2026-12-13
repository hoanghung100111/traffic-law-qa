"""Lossless in-process async streaming singleflight with monotonic seq & overflow protection."""

import asyncio
import contextlib
from collections.abc import AsyncIterator, Callable
from typing import Any

_STREAM_END = object()
_STREAM_OVERFLOW = object()


class _StreamBroadcast:
    """Single leader broadcasting lossless monotonic-seq SSE events to N async subscribers."""

    def __init__(
        self,
        stream_factory: Callable[[], AsyncIterator[dict[str, object]]],
        *,
        max_buffer_events: int = 512,
        subscriber_queue_size: int = 128,
        on_finish: Callable[[], None],
    ) -> None:
        self._factory = stream_factory
        self._max_buffer = max(16, max_buffer_events)
        self._queue_size = max(8, subscriber_queue_size)
        self._on_finish = on_finish
        self._history: list[dict[str, object]] = []
        self._history_truncated = False
        self._seq = 0
        self._subscribers: set[asyncio.Queue[object]] = set()
        self._overflowed: set[asyncio.Queue[object]] = set()
        self._done = False
        self._leader_task: asyncio.Task[None] | None = None

    def start(self) -> None:
        """Spawn the single leader coroutine driving upstream retrieval and LLM streaming."""
        self._leader_task = asyncio.create_task(self._run_leader())

    def try_subscribe(
        self,
    ) -> tuple[bool, list[dict[str, object]], asyncio.Queue[object] | None, bool]:
        """Atomically join if lossless replay is possible; otherwise decline so caller isolates."""
        if self._history_truncated:
            return False, [], None, self._done
        q: asyncio.Queue[object] = asyncio.Queue(maxsize=self._queue_size)
        snapshot = list(self._history)
        if not self._done:
            self._subscribers.add(q)
        return True, snapshot, q, self._done

    def unsubscribe(self, queue: asyncio.Queue[object]) -> None:
        """Remove a disconnected subscriber; cancel leader only when zero subscribers remain."""
        self._subscribers.discard(queue)
        self._overflowed.discard(queue)
        if not self._subscribers and not self._done and self._leader_task is not None:
            self._leader_task.cancel()

    def is_overflowed(self, queue: asyncio.Queue[object]) -> bool:
        """Return True if this slow subscriber hit queue backpressure and was terminated."""
        return queue in self._overflowed

    async def _run_leader(self) -> None:
        gen: AsyncIterator[dict[str, object]] | None = None
        try:
            gen = self._factory()
            async for item in gen:
                self._seq += 1
                stamped: dict[str, object] = {**item, "seq": self._seq}
                if not self._history_truncated:
                    if len(self._history) < self._max_buffer:
                        self._history.append(stamped)
                    else:
                        self._history_truncated = True
                        self._history.clear()
                self._publish(stamped)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            self._seq += 1
            err_ev: dict[str, object] = {
                "v": 1,
                "seq": self._seq,
                "event": "error",
                "code": "stream_failure",
                "recoverable": True,
                "message": "Không thể hoàn tất luồng trả lời lúc này.",
            }
            self._publish(err_ev)
        finally:
            self._done = True
            self._publish_terminal(_STREAM_END)
            self._on_finish()
            if gen is not None:
                aclose = getattr(gen, "aclose", None)
                if callable(aclose):
                    with contextlib.suppress(Exception):
                        await aclose()

    def _publish(self, item: dict[str, object]) -> None:
        for q in list(self._subscribers):
            try:
                q.put_nowait(item)
            except asyncio.QueueFull:
                # Never silently drop a legal delta: isolate and terminate the slow subscriber.
                self._subscribers.discard(q)
                self._overflowed.add(q)
                while not q.empty():
                    with contextlib.suppress(asyncio.QueueEmpty):
                        q.get_nowait()
                with contextlib.suppress(asyncio.QueueFull):
                    q.put_nowait(_STREAM_OVERFLOW)

    def _publish_terminal(self, sentinel: object) -> None:
        for q in list(self._subscribers):
            if q.full():
                self._subscribers.discard(q)
                self._overflowed.add(q)
                while not q.empty():
                    with contextlib.suppress(asyncio.QueueEmpty):
                        q.get_nowait()
                with contextlib.suppress(asyncio.QueueFull):
                    q.put_nowait(_STREAM_OVERFLOW)
                continue
            with contextlib.suppress(asyncio.QueueFull):
                q.put_nowait(sentinel)


class AsyncStreamingSingleflight:
    """Lossless singleflight coalescing concurrent identical SSE streams without dropping tokens."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        max_buffer_events: int = 512,
        subscriber_queue_size: int = 128,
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
        """Join an in-flight lossless stream, or run an isolated stream if replay was truncated."""
        if not self._enabled:
            seq = 0
            async for ev in stream_factory():
                seq += 1
                yield {**ev, "seq": seq}
            return

        existing = self._active.get(key)
        if existing is not None:
            can_join, replay, queue, already_done = existing.try_subscribe()
            if not can_join or queue is None:
                # Late subscriber arrived after replay buffer limit: run isolated lossless stream.
                seq = 0
                async for ev in stream_factory():
                    seq += 1
                    yield {**ev, "seq": seq}
                return
            flight = existing
            is_follower = True
            if on_coalesced is not None:
                on_coalesced()
        else:

            def _cleanup() -> None:
                self._active.pop(key, None)

            flight = _StreamBroadcast(
                stream_factory,
                max_buffer_events=self._max_buffer,
                subscriber_queue_size=self._queue_size,
                on_finish=_cleanup,
            )
            self._active[key] = flight
            _, replay, queue, already_done = flight.try_subscribe()
            assert queue is not None
            flight.start()
            is_follower = False

        last_seq = 0
        try:
            for past in replay:
                raw_seq = past.get("seq")
                ev_seq = raw_seq if isinstance(raw_seq, int) else 0
                if ev_seq and ev_seq <= last_seq:
                    continue
                if ev_seq:
                    last_seq = ev_seq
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
                if item is _STREAM_OVERFLOW or flight.is_overflowed(queue):
                    yield {
                        "v": 1,
                        "event": "error",
                        "code": "slow_consumer_overflow",
                        "recoverable": True,
                        "message": (
                            "Kết nối nhận quá chậm; luồng đã dừng an toàn để tránh mất nội dung."
                        ),
                    }
                    break
                ev_seq = int(item.get("seq", 0)) if isinstance(item.get("seq"), int) else 0
                if ev_seq and ev_seq <= last_seq:
                    continue
                if ev_seq and last_seq and ev_seq != last_seq + 1:
                    yield {
                        "v": 1,
                        "event": "error",
                        "code": "sequence_gap_detected",
                        "recoverable": True,
                        "message": "Phát hiện thiếu gói dữ liệu trong luồng; vui lòng thử lại.",
                    }
                    break
                if ev_seq:
                    last_seq = ev_seq
                if is_follower and item.get("event") == "metadata":
                    yield {**item, "coalesced": True}
                else:
                    yield item
        finally:
            flight.unsubscribe(queue)
