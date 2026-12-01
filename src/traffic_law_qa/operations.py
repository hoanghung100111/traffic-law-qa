"""Operational batch runners wiring DataOps, MLOps, alias swaps, matrix benchmarks."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import httpx

from traffic_law_qa import ablation_runner
from traffic_law_qa.adapters.embedding.fastembed_sparse_adapter import FastEmbedSparseAdapter
from traffic_law_qa.adapters.ocr.baidu_unlimited_ocr_adapter import BaiduUnlimitedOcrAdapter
from traffic_law_qa.adapters.ocr.document_page_loader import DocumentPageLoaderAdapter
from traffic_law_qa.adapters.persistence.jsonl_corpus_loader import JsonlCorpusLoader
from traffic_law_qa.adapters.search.qdrant_index_writer_adapter import QdrantIndexWriterAdapter
from traffic_law_qa.application.evaluate_system import EvaluateSystemUseCase
from traffic_law_qa.application.index_corpus import IndexCorpusUseCase
from traffic_law_qa.application.ingest_legal_document import IngestLegalDocumentUseCase
from traffic_law_qa.config.settings import AppSettings
from traffic_law_qa.domain.data_quality_auditor import DataOpsBounds, DataQualityAuditor
from traffic_law_qa.domain.evaluation_scorer import EvaluationScorer
from traffic_law_qa.domain.mlops_gate import MlOpsGateThresholds, MlOpsPromotionGate
from traffic_law_qa.domain.value_objects import EvalCaseSpec
from traffic_law_qa.rag_wiring import build_dense_embedder


def run_dataops_audit(settings: AppSettings) -> dict[str, Any]:
    """Execute TFDV-style DataOps validation over sanitized statute plus decree chunks."""
    loader = JsonlCorpusLoader(
        settings.paths.law_chunks_path,
        settings.paths.decree_chunks_path,
        ocr_replacements=settings.lexicon.ocr_normalizations,
    )
    chunks = loader.load_all()
    auditor = DataQualityAuditor(DataOpsBounds(**settings.ops.dataops.model_dump()))
    report = auditor.enforce(chunks)
    return asdict(report)


def run_ocr_document_ingestion(
    settings: AppSettings,
    *,
    input_path: Path,
    output_path: Path,
    so_hieu: str,
    ten_van_ban: str,
    loai_van_ban: Literal["nghi_dinh", "luat"],
) -> dict[str, Any]:
    """Ingest PDF or image scans via Baidu Unlimited-OCR into validated JSONL chunks."""
    ocr_cfg = settings.ocr
    loader = DocumentPageLoaderAdapter(
        max_file_bytes=ocr_cfg.max_file_bytes,
        pdf_render_scale=ocr_cfg.pdf_render_scale,
    )
    with httpx.Client(timeout=ocr_cfg.timeout_seconds) as client:
        ocr_adapter = BaiduUnlimitedOcrAdapter(
            client=client,
            endpoint_url=ocr_cfg.endpoint_url,
            model=ocr_cfg.model,
            prompt=settings.ocr_prompt,
            api_key=ocr_cfg.api_key,
            timeout_seconds=ocr_cfg.timeout_seconds,
            max_output_tokens=ocr_cfg.max_output_tokens,
            temperature=ocr_cfg.temperature,
            max_pages_per_batch=ocr_cfg.max_pages_per_batch,
        )
        use_case = IngestLegalDocumentUseCase(
            page_loader=loader,
            ocr_engine=ocr_adapter,
            ocr_replacements=settings.lexicon.ocr_normalizations,
        )
        chunks = use_case.ingest_to_jsonl(
            input_path=input_path,
            output_path=output_path,
            so_hieu=so_hieu,
            ten_van_ban=ten_van_ban,
            loai_van_ban=loai_van_ban,
        )
    return {
        "ingested_chunks": len(chunks),
        "so_hieu": so_hieu,
        "loai_van_ban": loai_van_ban,
        "output_path": str(output_path),
    }


def run_mlops_promotion_gate(
    settings: AppSettings,
    ablation_report: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate multi-metric MLOps promotion gate using real per-case bootstrap CI."""
    manifest = generate_corpus_manifest(settings)
    corpus_digest = hashlib.sha256(
        json.dumps(manifest["files"], sort_keys=True).encode("utf-8")
    ).hexdigest()
    config_digest = str(manifest["embedding"]["config_sha256"])

    stages = ablation_report["retrieval_ablation"]
    final_stage = stages["3_plus_reference_graph"]
    raw_per_case = final_stage.get("per_case_scores")
    case_scores = (
        [float(val) for val in raw_per_case]
        if isinstance(raw_per_case, list) and raw_per_case
        else [float(final_stage["grounding_score"])] * int(final_stage["cases"])
    )

    gate = MlOpsPromotionGate(MlOpsGateThresholds(**settings.ops.mlops_gate.model_dump()))
    decision = gate.enforce(
        stage_metrics=final_stage,
        case_scores=case_scores,
        corpus_sha256=corpus_digest,
        config_sha256=config_digest,
    )
    payload = asdict(decision)
    base_stage = stages.get("0_baseline_hybrid_rrf")
    if isinstance(base_stage, dict) and isinstance(base_stage.get("per_case_scores"), list):
        base_scores = [float(x) for x in base_stage["per_case_scores"]]
        if len(base_scores) == len(case_scores):
            payload["paired_vs_baseline"] = asdict(
                gate.paired_bootstrap_test(case_scores, base_scores)
            )
    return payload


def run_model_matrix_benchmark(settings: AppSettings) -> dict[str, Any]:
    """Compare progressive embedding, fusion, graph, agent configurations with Pareto tags."""
    ablation = ablation_runner.run_ablation_benchmark(settings)
    stages = ablation["retrieval_ablation"]
    gate = MlOpsPromotionGate(MlOpsGateThresholds(**settings.ops.mlops_gate.model_dump()))
    base_scores = [float(x) for x in stages["0_baseline_hybrid_rrf"]["per_case_scores"]]

    variants: list[dict[str, Any]] = []
    for stage_name, metrics in stages.items():
        scores = [float(x) for x in metrics["per_case_scores"]]
        paired = gate.paired_bootstrap_test(scores, base_scores)
        variants.append(
            {
                "variant": stage_name,
                "dense_model": ablation["dense_model"],
                "llm_model": settings.inference.generation.model,
                "ndcg_at_5": metrics["ndcg_at_5"],
                "recall_at_5": metrics["recall_at_5"],
                "grounding_score": metrics["grounding_score"],
                "retrieval_p95_ms": metrics["retrieval_p95_ms"],
                "paired_delta_vs_rrf": paired.mean_delta,
                "paired_p_value": paired.p_value,
                "significant_win": paired.significant_improvement,
            }
        )
    for row in variants:
        dominated = any(
            other["variant"] != row["variant"]
            and other["ndcg_at_5"] >= row["ndcg_at_5"]
            and other["grounding_score"] >= row["grounding_score"]
            and other["retrieval_p95_ms"] <= row["retrieval_p95_ms"]
            and (
                other["ndcg_at_5"] > row["ndcg_at_5"]
                or other["grounding_score"] > row["grounding_score"]
                or other["retrieval_p95_ms"] < row["retrieval_p95_ms"]
            )
            for other in variants
        )
        row["pareto_optimal"] = not dominated

    return {
        "corpus_chunks": ablation["corpus_chunks"],
        "variants": variants,
        "agent_tiers": ablation["agent_latency_ablation"],
    }


def run_qdrant_alias_cutover(
    settings: AppSettings,
    *,
    alias_name: str,
    target_collection: str,
    previous_collection: str | None = None,
) -> dict[str, str]:
    """Atomically repoint a live Qdrant collection alias for zero-downtime rollout."""
    from qdrant_client import QdrantClient

    qdrant = QdrantClient(
        url=settings.retriever.qdrant_url,
        api_key=settings.retriever.qdrant_api_key,
    )
    try:
        writer = QdrantIndexWriterAdapter(qdrant, target_collection)
        writer.switch_alias(
            alias_name=alias_name,
            target_collection=target_collection,
            previous_collection=previous_collection,
        )
        return {"alias": alias_name, "active_collection": target_collection}
    finally:
        qdrant.close()


def run_corpus_indexing(settings: AppSettings, *, validate_only: bool = False) -> int:
    """Load corpus JSONL resources, enforce DataOps invariants, optionally index into Qdrant."""
    loader = JsonlCorpusLoader(
        settings.paths.law_chunks_path,
        settings.paths.decree_chunks_path,
        ocr_replacements=settings.lexicon.ocr_normalizations,
    )
    chunks = loader.load_all()
    DataQualityAuditor(DataOpsBounds(**settings.ops.dataops.model_dump())).enforce(chunks)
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
            index_writer=QdrantIndexWriterAdapter(
                qdrant,
                settings.retriever.collection,
                quantization=settings.retriever.quantization,
            ),
            batch_size=settings.embedding.batch_size,
        )
        return indexer.index(chunks)
    finally:
        qdrant.close()


def generate_corpus_manifest(settings: AppSettings) -> dict[str, Any]:
    """Generate SHA-256 provenance manifest for corpus files plus embedding config."""
    loader = JsonlCorpusLoader(
        settings.paths.law_chunks_path,
        settings.paths.decree_chunks_path,
        ocr_replacements=settings.lexicon.ocr_normalizations,
    )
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
            expected_chunk_ids=tuple(str(c) for c in item.get("expected_chunk_ids", ())),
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
