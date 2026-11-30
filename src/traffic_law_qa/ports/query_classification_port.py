"""Port for an optional external query classifier."""

from dataclasses import dataclass
from typing import Protocol

from traffic_law_qa.domain.value_objects import QueryClass, QueryDifficulty


@dataclass(frozen=True)
class QueryClassification:
    query_class: QueryClass
    difficulty: QueryDifficulty | None


class QueryClassificationPort(Protocol):
    def classify(self, query: str) -> QueryClassification | None:
        """Return a confident decision, or None to use the local classifier."""
        ...
