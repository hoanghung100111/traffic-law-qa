"""Pure domain MLOps promotion gate with ARES triad checks plus paired bootstrap."""

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from traffic_law_qa.domain.exceptions import EvaluationGateError, ValidationError


@dataclass(frozen=True)
class MlOpsGateThresholds:
    """Multi-dimensional RAG quality plus latency budget thresholds."""

    min_recall_at_5: float = 0.80
    min_mrr_at_5: float = 0.60
    min_ndcg_at_5: float = 0.65
    min_grounding_score: float = 0.88
    max_retrieval_p95_ms: float = 500.0
    bootstrap_resamples: int = 200
    random_seed: int = 42


@dataclass(frozen=True)
class PairedBootstrapOutcome:
    """Statistical comparison between candidate model version versus baseline."""

    mean_delta: float
    delta_ci_95: tuple[float, float]
    p_value: float
    significant_improvement: bool
    non_inferior: bool


@dataclass(frozen=True)
class MlOpsPromotionDecision:
    """Auditable experiment promotion artifact backed by Google ML Test Score pillars."""

    decision: str
    corpus_sha256: str
    config_sha256: str
    metrics: dict[str, float]
    grounding_ci_95: tuple[float, float]
    ml_test_score_pillars: dict[str, bool]
    ml_test_score_passed: int
    failed_checks: tuple[str, ...]


class MlOpsPromotionGate:
    """Evaluates candidate RAG runs across IR relevance, grounding CI, latency SLOs."""

    def __init__(self, thresholds: MlOpsGateThresholds) -> None:
        self._thresholds = thresholds

    def evaluate(
        self,
        stage_metrics: Mapping[str, float],
        case_scores: Sequence[float],
        corpus_sha256: str,
        config_sha256: str,
        *,
        data_validated: bool = True,
        infra_reproducible: bool = True,
        monitoring_wired: bool = True,
    ) -> MlOpsPromotionDecision:
        """Compute bootstrap 95% CI plus ML Test Score pillars returning PROMOTE or BLOCK."""
        recall = float(stage_metrics.get("recall_at_5", 0.0))
        mrr = float(stage_metrics.get("mrr_at_5", 0.0))
        ndcg = float(stage_metrics.get("ndcg_at_5", 0.0))
        grounding = float(stage_metrics.get("grounding_score", 0.0))
        p95_ms = float(stage_metrics.get("retrieval_p95_ms", math.inf))

        failures: list[str] = []
        if len(corpus_sha256) != 64 or len(config_sha256) != 64:
            failures.append("Missing SHA-256 provenance digest for corpus or config")
        if recall < self._thresholds.min_recall_at_5:
            failures.append(f"Recall@5 {recall:.4f} < {self._thresholds.min_recall_at_5}")
        if mrr < self._thresholds.min_mrr_at_5:
            failures.append(f"MRR@5 {mrr:.4f} < {self._thresholds.min_mrr_at_5}")
        if ndcg < self._thresholds.min_ndcg_at_5:
            failures.append(f"nDCG@5 {ndcg:.4f} < {self._thresholds.min_ndcg_at_5}")
        if grounding < self._thresholds.min_grounding_score:
            failures.append(f"Grounding {grounding:.4f} < {self._thresholds.min_grounding_score}")
        if p95_ms > self._thresholds.max_retrieval_p95_ms:
            max_p95 = self._thresholds.max_retrieval_p95_ms
            failures.append(f"Retrieval p95 {p95_ms:.2f}ms > {max_p95}ms")

        ci_low, ci_high = self._bootstrap_ci_95(case_scores)
        model_ok = len(failures) == 0
        pillars = {
            "data_validation": data_validated,
            "model_evaluation": model_ok,
            "infrastructure_reproducibility": infra_reproducible,
            "production_monitoring": monitoring_wired,
        }
        if not all(pillars.values()) and model_ok:
            failures.append("One or more ML Test Score readiness pillars failed")

        return MlOpsPromotionDecision(
            decision="PROMOTE" if not failures else "BLOCK",
            corpus_sha256=corpus_sha256,
            config_sha256=config_sha256,
            metrics={
                "recall_at_5": round(recall, 4),
                "mrr_at_5": round(mrr, 4),
                "ndcg_at_5": round(ndcg, 4),
                "grounding_score": round(grounding, 4),
                "retrieval_p95_ms": round(p95_ms, 3),
            },
            grounding_ci_95=(ci_low, ci_high),
            ml_test_score_pillars=pillars,
            ml_test_score_passed=sum(1 for ok in pillars.values() if ok),
            failed_checks=tuple(failures),
        )

    def enforce(
        self,
        stage_metrics: Mapping[str, float],
        case_scores: Sequence[float],
        corpus_sha256: str,
        config_sha256: str,
    ) -> MlOpsPromotionDecision:
        """Raise EvaluationGateError when candidate run fails promotion thresholds."""
        result = self.evaluate(stage_metrics, case_scores, corpus_sha256, config_sha256)
        if result.decision != "PROMOTE":
            raise EvaluationGateError("; ".join(result.failed_checks))
        return result

    def paired_bootstrap_test(
        self,
        candidate_scores: Sequence[float],
        baseline_scores: Sequence[float],
        non_inferiority_margin: float = 0.02,
    ) -> PairedBootstrapOutcome:
        """Test statistical superiority or non-inferiority across paired benchmark cases."""
        if not candidate_scores or len(candidate_scores) != len(baseline_scores):
            raise ValidationError("Paired bootstrap requires equal non-empty score sequences")
        n = len(candidate_scores)
        diffs = [c - b for c, b in zip(candidate_scores, baseline_scores, strict=True)]
        mean_delta = sum(diffs) / n

        rng = random.Random(self._thresholds.random_seed)
        boot_deltas: list[float] = []
        non_positive = 0
        for _ in range(self._thresholds.bootstrap_resamples):
            sample_mean = sum(rng.choice(diffs) for _ in range(n)) / n
            boot_deltas.append(sample_mean)
            if sample_mean <= 0.0:
                non_positive += 1

        boot_deltas.sort()
        low_idx = max(0, int(math.floor(0.025 * len(boot_deltas))))
        high_idx = min(len(boot_deltas) - 1, int(math.ceil(0.975 * len(boot_deltas))) - 1)
        ci_low = round(boot_deltas[low_idx], 4)
        ci_high = round(boot_deltas[high_idx], 4)
        p_val = round(non_positive / len(boot_deltas), 4)
        return PairedBootstrapOutcome(
            mean_delta=round(mean_delta, 4),
            delta_ci_95=(ci_low, ci_high),
            p_value=p_val,
            significant_improvement=(p_val < 0.05 and mean_delta > 0.0),
            non_inferior=(ci_low >= -abs(non_inferiority_margin)),
        )

    def _bootstrap_ci_95(self, scores: Sequence[float]) -> tuple[float, float]:
        if not scores:
            return 0.0, 0.0
        rng = random.Random(self._thresholds.random_seed)
        n = len(scores)
        means = sorted(
            sum(rng.choice(scores) for _ in range(n)) / n
            for _ in range(self._thresholds.bootstrap_resamples)
        )
        low_idx = max(0, int(math.floor(0.025 * len(means))))
        high_idx = min(len(means) - 1, int(math.ceil(0.975 * len(means))) - 1)
        return round(means[low_idx], 4), round(means[high_idx], 4)
