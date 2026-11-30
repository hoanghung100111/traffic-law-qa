"""Pure domain scorer evaluating retrieval grounding, latency percentiles, gates."""

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from traffic_law_qa.domain.exceptions import EvaluationGateError, ValidationError
from traffic_law_qa.domain.value_objects import EvalCaseOutcome, EvalCaseSpec, RetrievalMetrics

SCORER_VERSION = "heuristic-v1"


class EvaluationScorer:
    """Computes legal citation accuracy scores, tail percentiles, gate checks."""

    @staticmethod
    def compute_retrieval_metrics(
        retrieved_chunk_ids: Sequence[str],
        expected_chunk_ids: Sequence[str],
        k: int = 5,
    ) -> RetrievalMetrics:
        """Compute Hit@1, Recall@k, MRR@k, nDCG@k against verified ground-truth chunk IDs."""
        if k < 1:
            raise ValidationError("Rank cutoff k must be positive")
        gold = set(expected_chunk_ids)
        if not gold:
            return RetrievalMetrics(hit_at_1=1.0, recall_at_k=1.0, mrr_at_k=1.0, ndcg_at_k=1.0)

        top_k = list(dict.fromkeys(retrieved_chunk_ids))[:k]
        if not top_k:
            return RetrievalMetrics(hit_at_1=0.0, recall_at_k=0.0, mrr_at_k=0.0, ndcg_at_k=0.0)

        hit_1 = 1.0 if top_k[0] in gold else 0.0
        hits_in_k = sum(1 for cid in top_k if cid in gold)
        recall_k = hits_in_k / len(gold)

        mrr_k = 0.0
        for rank, cid in enumerate(top_k, start=1):
            if cid in gold:
                mrr_k = 1.0 / rank
                break

        dcg = sum(
            (1.0 / math.log2(rank + 1)) for rank, cid in enumerate(top_k, start=1) if cid in gold
        )
        ideal_hits = min(len(gold), k)
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
        ndcg_k = (dcg / idcg) if idcg > 0.0 else 0.0

        return RetrievalMetrics(
            hit_at_1=round(hit_1, 6),
            recall_at_k=round(recall_k, 6),
            mrr_at_k=round(mrr_k, 6),
            ndcg_at_k=round(ndcg_k, 6),
        )

    @staticmethod
    def percentile(values: Sequence[float], quantile: float) -> float | None:
        """Calculate nearest-rank percentile in milliseconds."""
        if not values:
            return None
        if not 0.0 < quantile <= 1.0:
            raise ValidationError("Percentile quantile must be in (0, 1]")
        ordered = sorted(values)
        index = max(0, math.ceil(len(ordered) * quantile) - 1)
        return round(ordered[index], 3)

    @staticmethod
    def score_case(
        spec: EvalCaseSpec,
        actual_path: str,
        answer: str,
        citations: Sequence[str],
        cache_hit: bool,
    ) -> EvalCaseOutcome:
        """Evaluate routing, article citation, document code, fine range."""
        path_correct = spec.expected_path == actual_path
        if spec.expected_path == "out_of_scope":
            return EvalCaseOutcome(
                case_id=spec.case_id,
                query=spec.query,
                expected_path=spec.expected_path,
                actual_path=actual_path,
                cache_hit=cache_hit,
                path_correct=path_correct,
                dieu_found=False,
                so_hieu_found=False,
                phat_in_range=False,
                score=1.0 if path_correct else 0.0,
            )

        dieu_found = True
        if spec.expected_dieu:
            dieu_found = False
            for article in spec.expected_dieu:
                pattern = re.compile(rf"\bđiều\s+{re.escape(str(article))}(?!\w)", re.IGNORECASE)
                if any(pattern.search(item) for item in citations) or pattern.search(answer):
                    dieu_found = True
                    break

        so_hieu_found = True
        if spec.expected_so_hieu:
            so_hieu_found = (
                any(spec.expected_so_hieu in item for item in citations)
                or spec.expected_so_hieu in answer
            )

        phat_in_range = True
        if spec.expected_phat_tu and spec.expected_phat_den:
            phat_in_range = False
            for amount in range(spec.expected_phat_tu, spec.expected_phat_den + 1, 100000):
                dotted = f"{amount:,}".replace(",", ".")
                if dotted in answer or str(amount) in answer:
                    phat_in_range = True
                    break
            if not phat_in_range:
                phat_in_range = (
                    f"{spec.expected_phat_tu:,}" in answer
                    or f"{spec.expected_phat_den:,}" in answer
                )

        checks = (path_correct, dieu_found, so_hieu_found, phat_in_range)
        return EvalCaseOutcome(
            case_id=spec.case_id,
            query=spec.query,
            expected_path=spec.expected_path,
            actual_path=actual_path,
            cache_hit=cache_hit,
            path_correct=path_correct,
            dieu_found=dieu_found,
            so_hieu_found=so_hieu_found,
            phat_in_range=phat_in_range,
            score=sum(checks) / len(checks),
        )

    @classmethod
    def verify_gate(
        cls,
        candidate: Mapping[str, Any],
        baseline: Mapping[str, Any],
        minimum_cases: int,
        maximum_score_drop: float,
    ) -> None:
        """Fail closed when candidate report regresses or violates integrity invariants."""
        if minimum_cases < 1 or not cls._is_unit_score(maximum_score_drop):
            raise EvaluationGateError("Invalid evaluation gate thresholds")
        candidate_avg, candidate_ids = cls._validate_report(candidate, minimum_cases)
        baseline_avg, baseline_ids = cls._validate_report(baseline, minimum_cases)

        dataset_hash = candidate.get("dataset_sha256")
        if (
            not isinstance(dataset_hash, str)
            or len(dataset_hash) != 64
            or any(ch not in "0123456789abcdef" for ch in dataset_hash)
            or dataset_hash != baseline.get("dataset_sha256")
        ):
            raise EvaluationGateError("Dataset SHA-256 mismatch between candidate vs baseline")

        scorer_ver = candidate.get("scorer_version")
        if (
            not isinstance(scorer_ver, str)
            or not scorer_ver
            or scorer_ver != baseline.get("scorer_version")
        ):
            raise EvaluationGateError("Scorer version mismatch between candidate vs baseline")

        if candidate_ids != baseline_ids:
            raise EvaluationGateError("Benchmark case ID set mismatch")
        if candidate_avg < baseline_avg - maximum_score_drop:
            raise EvaluationGateError(
                "Candidate evaluation score dropped below permitted threshold"
            )

    @classmethod
    def _validate_report(
        cls, report: Mapping[str, Any], minimum_cases: int
    ) -> tuple[float, set[str]]:
        results = report.get("results")
        total = report.get("total")
        if (
            not isinstance(results, list)
            or type(total) is not int
            or total != len(results)
            or total < minimum_cases
        ):
            raise EvaluationGateError("Insufficient or malformed evaluation cases")
        scores: list[float] = []
        ids: set[str] = set()
        for item in results:
            if (
                not isinstance(item, Mapping)
                or "error" in item
                or not cls._is_unit_score(item.get("score"))
            ):
                raise EvaluationGateError("Evaluation case failed or reported invalid score")
            case_id = item.get("id")
            if not isinstance(case_id, str) or not case_id or case_id in ids:
                raise EvaluationGateError("Missing or duplicate benchmark case ID")
            ids.add(case_id)
            scores.append(float(item["score"]))
        average = report.get("avg_score")
        if not isinstance(average, (int, float)) or not cls._is_unit_score(average):
            raise EvaluationGateError("Reported average score disagrees with case scores")
        avg_val = float(average)
        if not math.isclose(avg_val, sum(scores) / total, abs_tol=1e-9):
            raise EvaluationGateError("Reported average score disagrees with case scores")
        return avg_val, ids

    @staticmethod
    def _is_unit_score(value: Any) -> bool:
        return type(value) in (int, float) and math.isfinite(value) and 0.0 <= float(value) <= 1.0
