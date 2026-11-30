"""Pure domain service classifying Vietnamese traffic-law queries by intent."""

import math
from collections.abc import Mapping, Sequence

from traffic_law_qa.domain.exceptions import ValidationError
from traffic_law_qa.domain.value_objects import QueryClass


class QueryClassifier:
    """Classifies queries using keyword rules followed by cosine prototype matching."""

    def __init__(
        self,
        similarity_threshold: float,
        prototypes: Mapping[str, Sequence[str]],
        prototype_embeddings: Sequence[Sequence[float]],
        keywords: Mapping[str, Sequence[str]],
    ) -> None:
        if not math.isfinite(similarity_threshold) or not 0.0 <= similarity_threshold <= 1.0:
            raise ValidationError("Similarity threshold must be between 0 and 1")
        self._threshold = similarity_threshold
        self._keyword_rules: tuple[tuple[QueryClass, tuple[str, ...]], ...] = (
            (QueryClass.OUT_OF_SCOPE, tuple(keywords.get("out_of_scope", ()))),
            (QueryClass.COMPLEX_LEGAL, tuple(keywords.get("complex_legal", ()))),
            (QueryClass.SIMPLE_LEGAL, tuple(keywords.get("simple_legal", ()))),
        )
        total_examples = sum(len(examples) for examples in prototypes.values())
        if total_examples == 0 or any(len(examples) == 0 for examples in prototypes.values()):
            raise ValidationError("Every query class requires at least one prototype example")
        if len(prototype_embeddings) != total_examples:
            raise ValidationError("Prototype embedding count does not match example count")

        self._centroids: dict[QueryClass, tuple[float, ...]] = {}
        offset = 0
        expected_dim: int | None = None
        for raw_category, examples in prototypes.items():
            category = QueryClass(raw_category)
            group = prototype_embeddings[offset : offset + len(examples)]
            offset += len(examples)
            for vec in group:
                if not vec or not all(math.isfinite(v) for v in vec):
                    raise ValidationError("Prototype vector contains non-finite values")
                if expected_dim is None:
                    expected_dim = len(vec)
                elif len(vec) != expected_dim:
                    raise ValidationError("Prototype vectors have inconsistent dimensions")
            assert expected_dim is not None
            mean = [sum(vec[i] for vec in group) / len(group) for i in range(expected_dim)]
            norm = math.sqrt(sum(val * val for val in mean))
            if norm == 0.0:
                raise ValidationError("Prototype centroid has zero norm")
            self._centroids[category] = tuple(val / norm for val in mean)
        self._dimension = expected_dim or 0

    def classify_by_keywords(self, query: str) -> QueryClass | None:
        """Return an immediate QueryClass when a deterministic keyword matches."""
        lowered = query.lower()
        for category, words in self._keyword_rules:
            if any(word in lowered for word in words):
                return category
        return None

    def classify_by_embedding(self, embedding: Sequence[float], query: str) -> QueryClass:
        """Classify a query vector against L2-normalized class centroids."""
        by_keyword = self.classify_by_keywords(query)
        if by_keyword is not None:
            return by_keyword
        if len(embedding) != self._dimension or not all(math.isfinite(v) for v in embedding):
            raise ValidationError("Invalid query embedding vector")
        best_category = QueryClass.OUT_OF_SCOPE
        best_score = -2.0
        for category, centroid in self._centroids.items():
            score = sum(a * b for a, b in zip(embedding, centroid, strict=True))
            if score > best_score:
                best_score = score
                best_category = category
        return best_category if best_score >= self._threshold else QueryClass.OUT_OF_SCOPE
