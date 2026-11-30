"""Application use case measuring tail latency or scoring evaluation datasets."""

import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from typing import Any

from traffic_law_qa.domain.evaluation_scorer import SCORER_VERSION, EvaluationScorer
from traffic_law_qa.domain.exceptions import ValidationError
from traffic_law_qa.domain.value_objects import EvalCaseSpec, LatencySummary


class EvaluateSystemUseCase:
    """Runs concurrent tail-latency benchmarks or accuracy evaluations."""

    @staticmethod
    def measure_latency(
        probe: Callable[[str], tuple[bool, dict[str, float]]],
        queries: Sequence[str],
        count: int,
        concurrency: int,
    ) -> LatencySummary:
        """Execute bounded concurrent probes returning p50/p95/p99 latency metrics."""
        if not queries or count < 1 or not 1 <= concurrency <= 50:
            raise ValidationError("Valid queries, positive count, concurrency in [1, 50] required")

        def run_single(index: int) -> tuple[float, bool, dict[str, float]]:
            started = time.perf_counter()
            ok, stages = probe(queries[index % len(queries)])
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return elapsed_ms, ok, stages

        wall_start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            outcomes = list(pool.map(run_single, range(count)))
        wall_seconds = round(time.perf_counter() - wall_start, 3)

        successful = [ms for ms, ok, _ in outcomes if ok]
        stage_totals: dict[str, list[float]] = {}
        for _, ok, stages in outcomes:
            if not ok:
                continue
            for name, val in stages.items():
                stage_totals.setdefault(name, []).append(val)
        stage_averages = {
            name: round(sum(vals) / len(vals), 3) for name, vals in stage_totals.items() if vals
        }

        return LatencySummary(
            requests=count,
            concurrency=concurrency,
            successes=len(successful),
            errors=count - len(successful),
            duration_seconds=wall_seconds,
            p50_ms=EvaluationScorer.percentile(successful, 0.50),
            p95_ms=EvaluationScorer.percentile(successful, 0.95),
            p99_ms=EvaluationScorer.percentile(successful, 0.99),
            stage_averages_ms=stage_averages,
        )

    @staticmethod
    def evaluate_cases(
        cases: Sequence[EvalCaseSpec],
        dataset_sha256: str,
        ask: Callable[[str], dict[str, Any]],
    ) -> dict[str, Any]:
        """Run benchmark cases producing a reproducible JSON report dictionary."""
        results: list[dict[str, Any]] = []
        scores: list[float] = []
        for spec in cases:
            try:
                payload = ask(spec.query)
                outcome = EvaluationScorer.score_case(
                    spec=spec,
                    actual_path=str(payload.get("query_class", "")),
                    answer=str(payload.get("answer", "")),
                    citations=tuple(payload.get("citations", ())),
                    cache_hit=bool(payload.get("cache_hit", False)),
                )
                row = asdict(outcome)
                row["id"] = row.pop("case_id")
                results.append(row)
                scores.append(outcome.score)
            except Exception as exc:  # noqa: BLE001
                results.append({"id": spec.case_id, "score": 0.0, "error": str(exc)})
                scores.append(0.0)

        avg = sum(scores) / len(scores) if scores else 0.0
        return {
            "dataset_sha256": dataset_sha256,
            "scorer_version": SCORER_VERSION,
            "avg_score": avg,
            "total": len(scores),
            "passed": sum(1 for val in scores if val >= 0.75),
            "results": results,
        }
