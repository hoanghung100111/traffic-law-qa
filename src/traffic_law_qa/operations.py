"""Operational batch runners wiring indexing, manifest, benchmark, gate workflows."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx

from traffic_law_qa.adapters.embedding.fastembed_sparse_adapter import FastEmbedSparseAdapter
from traffic_law_qa.adapters.persistence.jsonl_corpus_loader import JsonlCorpusLoader
from traffic_law_qa.adapters.search.qdrant_index_writer_adapter import QdrantIndexWriterAdapter
from traffic_law_qa.application.evaluate_system import EvaluateSystemUseCase
from traffic_law_qa.application.index_corpus import IndexCorpusUseCase
from traffic_law_qa.config.settings import AppSettings
from traffic_law_qa.domain.evaluation_scorer import EvaluationScorer
from traffic_law_qa.domain.value_objects import EvalCaseSpec
from traffic_law_qa.rag_wiring import build_dense_embedder


def run_corpus_indexing(settings: AppSettings, *, validate_only: bool = False) -> int:
    """Load corpus JSONL resources, validate invariants, optionally index into Qdrant."""
    loader = JsonlCorpusLoader(settings.paths.law_chunks_path, settings.paths.decree_chunks_path)
    chunks = loader.load_all()
    if validate_only:
        return len(chunks)

    from fastembed import SparseTextEmbedding
    from qdrant_client import QdrantClient

    qdrant = QdrantClient(
        url=settings.retriever.qdrant_url,
        api_key=settings.retriever.qdrant_api_key,
    )
    try:
        indexer = IndexCorpusUseCase(
            dense_embedder=build_dense_embedder(settings),
            sparse_embedder=FastEmbedSparseAdapter(
                SparseTextEmbedding(settings.retriever.sparse_model)
            ),
            index_writer=QdrantIndexWriterAdapter(qdrant, settings.retriever.collection),
            batch_size=settings.embedding.batch_size,
        )
        return indexer.index(chunks)
    finally:
        qdrant.close()


def generate_corpus_manifest(settings: AppSettings) -> dict[str, Any]:
    """Generate SHA-256 provenance manifest for corpus files plus embedding config."""
    loader = JsonlCorpusLoader(settings.paths.law_chunks_path, settings.paths.decree_chunks_path)
    cfg_bytes = (settings.root_dir / "configs" / "embedding.toml").read_bytes()
    return loader.build_manifest(
        embedding_model=settings.embedding.model_name,
        max_length=settings.embedding.max_length,
        model_revision=settings.embedding.model_revision,
        config_bytes=cfg_bytes,
    )


def run_http_latency_benchmark(
    url: str,
    cases_path: Path,
    count: int,
    concurrency: int,
    timeout_seconds: float,
    bearer_token: str | None = None,
) -> dict[str, Any]:
    """Benchmark an HTTP /query endpoint reporting p50/p95/p99 plus stage timings."""
    queries = [str(item["query"]) for item in json.loads(cases_path.read_text(encoding="utf-8"))]
    headers = {"Authorization": f"Bearer {bearer_token}"} if bearer_token else {}
    with httpx.Client(timeout=timeout_seconds, headers=headers) as client:

        def probe(query_text: str) -> tuple[bool, dict[str, float]]:
            try:
                resp = client.post(url, json={"query": query_text})
                if not resp.is_success:
                    return False, {}
                stages = resp.json().get("stage_timings_ms") or {}
                return True, {str(k): float(v) for k, v in stages.items()}
            except (httpx.HTTPError, ValueError):
                return False, {}

        return asdict(EvaluateSystemUseCase.measure_latency(probe, queries, count, concurrency))


def run_http_evaluation(gateway_url: str, cases_path: Path) -> dict[str, Any]:
    """Run evaluation cases against a live /query endpoint."""
    raw = cases_path.read_bytes()
    specs = [
        EvalCaseSpec(
            case_id=str(item["id"]),
            query=str(item["query"]),
            expected_path=str(item["path"]),
            expected_dieu=tuple(int(d) for d in item.get("expected_dieu", ())),
            expected_so_hieu=str(item.get("expected_so_hieu", "")),
            expected_phat_tu=item.get("expected_phat_tu"),
            expected_phat_den=item.get("expected_phat_den"),
        )
        for item in json.loads(raw)
    ]
    endpoint = f"{gateway_url.rstrip('/')}/query"
    with httpx.Client(timeout=30.0) as client:
        return EvaluateSystemUseCase.evaluate_cases(
            specs,
            hashlib.sha256(raw).hexdigest(),
            lambda q: dict(client.post(endpoint, json={"query": q}).json()),
        )


def verify_evaluation_gate(
    settings: AppSettings,
    candidate_path: Path,
    baseline_path: Path,
) -> None:
    """Verify candidate evaluation report against baseline thresholds."""
    EvaluationScorer.verify_gate(
        candidate=json.loads(candidate_path.read_text(encoding="utf-8")),
        baseline=json.loads(baseline_path.read_text(encoding="utf-8")),
        minimum_cases=settings.eval_gate.minimum_cases,
        maximum_score_drop=settings.eval_gate.maximum_score_drop,
    )
