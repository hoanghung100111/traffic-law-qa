"""FastEmbed ONNX dense embedding adapter enabling low-latency CPU inference."""

from collections.abc import Sequence
from typing import Any

from traffic_law_qa.domain.exceptions import DependencyUnavailableError, ValidationError


class FastEmbedDenseAdapter:
    """Encodes texts into dense vectors using quantized ONNX Runtime via FastEmbed."""

    def __init__(self, model: Any, dimension: int, max_texts: int = 256) -> None:
        self._model = model
        self._dimension = dimension
        self._max_texts = max_texts

    @property
    def dimension(self) -> int:
        """Return dense vector dimension."""
        return self._dimension

    def embed_documents(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        """Batch-encode texts via ONNX Runtime returning normalized float tuples."""
        if not texts:
            raise ValidationError("Texts cannot be empty")
        if len(texts) > self._max_texts:
            raise ValidationError(f"Maximum {self._max_texts} texts allowed per encode call")
        try:
            vectors = list(self._model.embed(list(texts)))
        except Exception as exc:  # noqa: BLE001
            raise DependencyUnavailableError("FastEmbed ONNX dense inference failed") from exc
        return [tuple(float(v) for v in row.tolist()) for row in vectors]

    def embed_query(self, query: str) -> tuple[float, ...]:
        """Encode one query string."""
        return self.embed_documents([query])[0]
