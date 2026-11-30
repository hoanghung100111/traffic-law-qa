"""Pure domain service routing queries to decree, statute, or combined search."""

import math
from collections.abc import Mapping, Sequence

from traffic_law_qa.domain.exceptions import ValidationError
from traffic_law_qa.domain.value_objects import LegalSource


class SourceRouter:
    """Selects a specific legal document source when prototype margin exceeds gap."""

    def __init__(
        self,
        prototypes: Mapping[str, Sequence[str]],
        prototype_embeddings: Sequence[Sequence[float]],
        gap: float,
    ) -> None:
        if not math.isfinite(gap) or gap < 0.0:
            raise ValidationError("Source gap must be non-negative")
        total = sum(len(items) for items in prototypes.values())
        if total == 0 or any(len(items) == 0 for items in prototypes.values()):
            raise ValidationError("Every legal source requires prototype examples")
        if len(prototype_embeddings) != total:
            raise ValidationError("Source prototype embedding count mismatch")

        self._gap = gap
        self._centroids: dict[LegalSource, tuple[float, ...]] = {}
        offset = 0
        dim: int | None = None
        for raw_source, examples in prototypes.items():
            source = LegalSource(raw_source)
            group = prototype_embeddings[offset : offset + len(examples)]
            offset += len(examples)
            for vec in group:
                if not vec or not all(math.isfinite(v) for v in vec):
                    raise ValidationError("Invalid source prototype vector")
                if dim is None:
                    dim = len(vec)
                elif len(vec) != dim:
                    raise ValidationError("Inconsistent source vector dimensions")
            assert dim is not None
            mean = [sum(vec[i] for vec in group) / len(group) for i in range(dim)]
            norm = math.sqrt(sum(val * val for val in mean))
            self._centroids[source] = tuple(val / norm if norm > 0.0 else val for val in mean)
        self._dimension = dim or 0

    def detect(self, embedding: Sequence[float]) -> LegalSource:
        """Choose specific LegalSource or fall back to LegalSource.ALL."""
        if len(self._centroids) < 2:
            return LegalSource.ALL
        if len(embedding) != self._dimension or not all(math.isfinite(v) for v in embedding):
            raise ValidationError("Query embedding dimension mismatch in source router")
        scored = sorted(
            (
                (sum(a * b for a, b in zip(embedding, centroid, strict=True)), source)
                for source, centroid in self._centroids.items()
            ),
            key=lambda item: item[0],
            reverse=True,
        )
        margin = scored[0][0] - scored[1][0]
        return scored[0][1] if margin > self._gap else LegalSource.ALL
