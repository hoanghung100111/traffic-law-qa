"""LiteLLM cloud embedding adapter enabling serverless low-RAM deployments."""

from collections.abc import Callable, Sequence
from typing import Any

from traffic_law_qa.domain.exceptions import DependencyUnavailableError, ValidationError


class LiteLLMEmbeddingAdapter:
    """Calls LiteLLM embedding providers returning fixed-dimension dense vectors."""

    def __init__(
        self,
        model: str,
        dimension: int,
        timeout_seconds: float,
        embedding_fn: Callable[..., Any],
    ) -> None:
        self._model = model
        self._dimension = dimension
        self._timeout = timeout_seconds
        self._embedding_fn = embedding_fn

    @property
    def dimension(self) -> int:
        """Return configured dense embedding dimension."""
        return self._dimension

    def embed_documents(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        """Request batch embeddings from the configured LiteLLM provider."""
        if not texts:
            raise ValidationError("Texts cannot be empty")
        try:
            result = self._embedding_fn(
                model=self._model,
                input=list(texts),
                timeout=self._timeout,
            )
            items = result["data"] if isinstance(result, dict) else result.data
            vectors = [
                tuple(
                    float(v)
                    for v in (item["embedding"] if isinstance(item, dict) else item.embedding)
                )
                for item in items
            ]
        except Exception as exc:  # noqa: BLE001
            raise DependencyUnavailableError("LiteLLM embedding request failed") from exc
        if len(vectors) != len(texts):
            raise DependencyUnavailableError("LiteLLM returned mismatched vector count")
        return vectors

    def embed_query(self, query: str) -> tuple[float, ...]:
        """Encode a single query string via LiteLLM."""
        return self.embed_documents([query])[0]
