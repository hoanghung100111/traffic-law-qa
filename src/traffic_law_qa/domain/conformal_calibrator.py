"""Pure domain split conformal calibrator bounding routing or abstention error rates."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from traffic_law_qa.domain.exceptions import ValidationError


@dataclass(frozen=True)
class ConformalDecision:
    """Calibrated prediction set decision with mathematical coverage guarantees."""

    top_label: str
    confidence: float
    margin: float
    prediction_set: tuple[str, ...]
    is_certain: bool


class SplitConformalCalibrator:
    """Computes finite-sample conformal quantiles over non-conformity scores."""

    def __init__(self, alpha: float = 0.05, default_quantile: float = 0.35) -> None:
        if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
            raise ValidationError("Conformal risk level alpha must lie in (0, 1)")
        if not math.isfinite(default_quantile) or not 0.0 <= default_quantile <= 1.0:
            raise ValidationError("Default non-conformity quantile must lie in [0, 1]")
        self._alpha = alpha
        self._q_hat = default_quantile

    @property
    def quantile_threshold(self) -> float:
        """Return calibrated non-conformity threshold q_hat."""
        return self._q_hat

    def fit(self, true_class_probabilities: Sequence[float]) -> float:
        """Calibrate q_hat from ground-truth class probabilities on calibration data."""
        if not true_class_probabilities:
            raise ValidationError("Calibration probabilities cannot be empty")
        non_conformities: list[float] = []
        for prob in true_class_probabilities:
            if not math.isfinite(prob) or not 0.0 <= prob <= 1.0:
                raise ValidationError("Calibration probability must lie in [0, 1]")
            non_conformities.append(1.0 - prob)
        non_conformities.sort()
        n = len(non_conformities)
        rank = math.ceil((n + 1) * (1.0 - self._alpha))
        idx = min(n - 1, max(0, rank - 1))
        self._q_hat = round(non_conformities[idx], 6)
        return self._q_hat

    def evaluate(
        self,
        class_probabilities: Mapping[str, float],
        min_margin: float = 0.08,
    ) -> ConformalDecision:
        """Construct conformal prediction set flagging singleton certainty."""
        if not class_probabilities:
            raise ValidationError("Class probabilities cannot be empty")
        ranked = sorted(class_probabilities.items(), key=lambda item: item[1], reverse=True)
        top_label, top_prob = ranked[0]
        second_prob = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = max(0.0, top_prob - second_prob)
        pred_set = tuple(label for label, prob in ranked if (1.0 - prob) <= self._q_hat)
        is_singleton = len(pred_set) == 1 and pred_set[0] == top_label and margin >= min_margin
        return ConformalDecision(
            top_label=top_label,
            confidence=round(top_prob, 6),
            margin=round(margin, 6),
            prediction_set=pred_set,
            is_certain=is_singleton,
        )

    @staticmethod
    def cosine_to_probabilities(
        cosine_scores: Mapping[str, float],
        temperature: float = 0.15,
    ) -> dict[str, float]:
        """Convert cosine similarities into calibrated softmax probabilities."""
        if not cosine_scores or temperature <= 0.0:
            raise ValidationError("Temperature must be positive with non-empty scores")
        max_s = max(cosine_scores.values())
        exps = {k: math.exp((v - max_s) / temperature) for k, v in cosine_scores.items()}
        total = sum(exps.values())
        return {k: val / total for k, val in exps.items()}
