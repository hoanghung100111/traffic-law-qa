"""Pure domain service classifying Vietnamese traffic-law queries with conformal margins."""

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from traffic_law_qa.domain.conformal_calibrator import SplitConformalCalibrator
from traffic_law_qa.domain.exceptions import ValidationError
from traffic_law_qa.domain.value_objects import QueryClass, QueryDifficulty

_TRAFFIC_GUARD_RE = re.compile(
    r"(?<!\w)(?:xe\s+máy|ô\s+tô|mô\s+tô|xe\s+tải|xe\s+khách|xe\s+đạp|xe\s+con|xe\s+cơ\s+giới|"
    r"giao\s+thông|lái\s+xe|bằng\s+lái|giấy\s+phép\s+lái\s+xe|đèn\s+đỏ|đèn\s+tín\s+hiệu|"
    r"nồng\s+độ\s+cồn|quá\s+tốc\s+độ|tốc\s+độ|biển\s+báo|làn\s+đường|ngược\s+chiều|"
    r"mũ\s+bảo\s+hiểm|nghị\s+định|điều\s+\d+|khoản\s+\d+|xử\s+phạt|mức\s+phạt|"
    r"phạt\s+tiền|trừ\s+điểm|csgt|cảnh\s+sát)(?!\w)",
    re.IGNORECASE | re.UNICODE,
)
_COMPARATIVE_RE = re.compile(
    r"(?<!\w)(?:so\s+sánh|khác\s+nhau|phân\s+biệt|điều\s+kiện|trường\s+hợp\s+nào)(?!\w)",
    re.IGNORECASE | re.UNICODE,
)
_MULTI_VIOLATION_RE = re.compile(
    r"(?:vừa\s+.{2,50}\s+vừa\s+|(?<!\w)(?:tổng\s+cộng|cộng\s+dồn|đồng\s+thời|nhiều\s+lỗi|"
    r"cùng\s+lúc|cả\s+hai\s+lỗi|trách\s+nhiệm\s+hình\s+sự)(?!\w))",
    re.IGNORECASE | re.UNICODE,
)


@dataclass(frozen=True)
class LocalRouteAssessment:
    """Detailed local intent decision with difficulty tier plus conformal certainty."""

    query_class: QueryClass
    difficulty: QueryDifficulty | None
    confidence: float
    margin: float
    is_certain: bool


class QueryClassifier:
    """Classifies queries using boundary-safe keyword rules plus conformal centroids."""

    def __init__(
        self,
        similarity_threshold: float,
        prototypes: Mapping[str, Sequence[str]],
        prototype_embeddings: Sequence[Sequence[float]],
        keywords: Mapping[str, Sequence[str]],
        conformal_quantile: float = 0.42,
    ) -> None:
        if not math.isfinite(similarity_threshold) or not 0.0 <= similarity_threshold <= 1.0:
            raise ValidationError("Similarity threshold must be between 0 and 1")
        self._threshold = similarity_threshold
        self._calibrator = SplitConformalCalibrator(default_quantile=conformal_quantile)
        self._keyword_patterns: tuple[tuple[QueryClass, tuple[re.Pattern[str], ...]], ...] = (
            (QueryClass.OUT_OF_SCOPE, self._compile_words(keywords.get("out_of_scope", ()))),
            (QueryClass.COMPLEX_LEGAL, self._compile_words(keywords.get("complex_legal", ()))),
            (QueryClass.SIMPLE_LEGAL, self._compile_words(keywords.get("simple_legal", ()))),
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

    @staticmethod
    def _compile_words(words: Sequence[str]) -> tuple[re.Pattern[str], ...]:
        return tuple(
            re.compile(rf"(?<!\w){re.escape(w.strip().lower())}(?!\w)", re.UNICODE)
            for w in words
            if w.strip()
        )

    def classify_by_keywords(self, query: str) -> QueryClass | None:
        """Return an immediate QueryClass using Unicode word boundaries plus domain guards."""
        lowered = query.lower()
        has_traffic_signal = bool(_TRAFFIC_GUARD_RE.search(lowered))
        if _MULTI_VIOLATION_RE.search(lowered):
            return QueryClass.COMPLEX_LEGAL
        for category, patterns in self._keyword_patterns:
            if category == QueryClass.OUT_OF_SCOPE and has_traffic_signal:
                continue
            if any(pat.search(lowered) for pat in patterns):
                return category
        return None

    def infer_difficulty(self, query: str, query_class: QueryClass) -> QueryDifficulty | None:
        """Infer EASY, MEDIUM, or HARD difficulty for tiered LLM call minimization."""
        if query_class == QueryClass.OUT_OF_SCOPE:
            return None
        if query_class == QueryClass.SIMPLE_LEGAL:
            return QueryDifficulty.EASY
        lowered = query.lower()
        if _MULTI_VIOLATION_RE.search(lowered):
            return QueryDifficulty.HARD
        if _COMPARATIVE_RE.search(lowered):
            return QueryDifficulty.MEDIUM
        return QueryDifficulty.HARD

    def classify_by_embedding(self, embedding: Sequence[float], query: str) -> QueryClass:
        """Classify a query vector against L2-normalized class centroids."""
        return self.assess(embedding, query).query_class

    def assess(self, embedding: Sequence[float], query: str) -> LocalRouteAssessment:
        """Evaluate keyword rules plus conformal centroid probabilities."""
        by_keyword = self.classify_by_keywords(query)
        if by_keyword is not None:
            return LocalRouteAssessment(
                query_class=by_keyword,
                difficulty=self.infer_difficulty(query, by_keyword),
                confidence=0.95,
                margin=0.90,
                is_certain=True,
            )
        if len(embedding) != self._dimension or not all(math.isfinite(v) for v in embedding):
            raise ValidationError("Invalid query embedding vector")
        raw_scores: dict[str, float] = {}
        best_category = QueryClass.OUT_OF_SCOPE
        best_score = -2.0
        for category, centroid in self._centroids.items():
            score = sum(a * b for a, b in zip(embedding, centroid, strict=True))
            raw_scores[str(category)] = score
            if score > best_score:
                best_score = score
                best_category = category

        chosen = best_category if best_score >= self._threshold else QueryClass.OUT_OF_SCOPE
        probs = SplitConformalCalibrator.cosine_to_probabilities(raw_scores)
        conformal = self._calibrator.evaluate(probs)
        return LocalRouteAssessment(
            query_class=chosen,
            difficulty=self.infer_difficulty(query, chosen),
            confidence=conformal.confidence,
            margin=conformal.margin,
            is_certain=conformal.is_certain and best_score >= self._threshold,
        )
