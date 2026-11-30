"""Abstract port contract for exact-match legal answer caching."""

from typing import Protocol

from traffic_law_qa.domain.entities import Answer


class AnswerCachePort(Protocol):
    """Stores or retrieves grounded legal answers keyed by exact query."""

    def get(self, query: str) -> Answer | None: ...

    def put(self, query: str, answer: Answer) -> None: ...
