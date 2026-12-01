"""Command-line entry point parsing arguments before delegating to bootstrap."""

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import uvicorn

from traffic_law_qa import ablation_runner, bootstrap, operations
from traffic_law_qa.config.loader import SettingsLoader


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for serve, index, manifest, latency, eval, ops."""
    parser = argparse.ArgumentParser(prog="traffic-law-qa")
    sub = parser.add_subparsers(dest="command", required=True)

    serve_cmd = sub.add_parser("serve", help="Start HTTP server for the selected role")
    serve_cmd.add_argument(
        "--role",
        choices=("unified", "gateway", "retriever", "embedder", "agent"),
        default="unified",
    )
    serve_cmd.add_argument("--host", default=None)
    serve_cmd.add_argument("--port", type=int, default=None)

    index_cmd = sub.add_parser("index", help="Validate legal corpus or index into Qdrant")
    index_cmd.add_argument("--validate-only", action="store_true")
    index_cmd.add_argument("--recreate", action="store_true")

    alias_cmd = sub.add_parser(
        "switch-alias",
        help="Atomically switch Qdrant collection alias for zero-downtime model upgrades",
    )
    alias_cmd.add_argument("--alias", required=True)
    alias_cmd.add_argument("--target", required=True)
    alias_cmd.add_argument("--previous", default=None)

    sub.add_parser("manifest", help="Output deterministic SHA-256 corpus provenance manifest")

    lat_cmd = sub.add_parser("latency", help="Measure p50/p95/p99 latency against a /query URL")
    lat_cmd.add_argument("--url", required=True, help="Target /query URL")
    lat_cmd.add_argument("--count", type=int, default=20)
    lat_cmd.add_argument("--concurrency", type=int, default=4)
    lat_cmd.add_argument("--timeout", type=float, default=60.0)

    eval_cmd = sub.add_parser("eval", help="Run evaluation benchmark against a live gateway")
    eval_cmd.add_argument("--gateway-url", default="http://localhost:8000")
    eval_cmd.add_argument("--output", type=Path, default=Path("data/eval_results.json"))

    gate_cmd = sub.add_parser(
        "check-gate", help="Verify candidate evaluation report against baseline"
    )
    gate_cmd.add_argument("candidate", type=Path)
    gate_cmd.add_argument("baseline", type=Path)

    sub.add_parser("ablation", help="Run reproducible 4-stage RAG accuracy plus latency ablation")
    sub.add_parser(
        "matrix-benchmark",
        help="Compare fusion, PPR graph, agent tiers with paired bootstrap plus Pareto frontier",
    )
    sub.add_parser("dataops-audit", help="Enforce TFDV-style corpus schema, skew, reference audit")
    mlops_cmd = sub.add_parser("mlops-gate", help="Enforce multi-metric MLOps promotion gate")
    mlops_cmd.add_argument("--report", type=Path, default=None, help="Optional ablation JSON file")

    ocr_cmd = sub.add_parser(
        "ocr-ingest",
        help="Transcribe legal PDF or image scans via Baidu Unlimited-OCR into JSONL",
    )
    ocr_cmd.add_argument("input_path", type=Path)
    ocr_cmd.add_argument("--output", type=Path, required=True)
    ocr_cmd.add_argument("--so-hieu", required=True)
    ocr_cmd.add_argument("--ten-van-ban", required=True)
    ocr_cmd.add_argument("--loai-van-ban", choices=("nghi_dinh", "luat"), required=True)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments delegating execution to composition root."""
    bootstrap.configure_logging()
    args = build_parser().parse_args(argv)
    settings = SettingsLoader().load()

    if args.command == "serve":
        container = bootstrap.build_production_container(settings=settings, role=args.role)
        host = args.host or settings.server.host
        port = args.port or settings.server.port
        uvicorn.run(container.http_app, host=host, port=port)
        return 0

    if args.command == "index":
        if args.recreate:
            sys.stderr.write(
                "Error: --recreate is disabled; set QDRANT_COLLECTION to a new name.\n"
            )
            return 2
        count = operations.run_corpus_indexing(settings, validate_only=args.validate_only)
        sys.stdout.write(json.dumps({"validated_or_indexed_chunks": count}) + "\n")
        return 0

    if args.command == "switch-alias":
        switched = operations.run_qdrant_alias_cutover(
            settings,
            alias_name=args.alias,
            target_collection=args.target,
            previous_collection=args.previous,
        )
        sys.stdout.write(json.dumps(switched, ensure_ascii=False) + "\n")
        return 0

    if args.command == "manifest":
        manifest = operations.generate_corpus_manifest(settings)
        sys.stdout.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        return 0

    if args.command == "latency":
        report = operations.run_http_latency_benchmark(
            url=args.url,
            cases_path=settings.paths.eval_cases_path,
            count=args.count,
            concurrency=args.concurrency,
            timeout_seconds=args.timeout,
            bearer_token=os.getenv("BENCHMARK_BEARER_TOKEN"),
        )
        sys.stdout.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        return 1 if report["errors"] else 0

    if args.command == "eval":
        report = operations.run_http_evaluation(args.gateway_url, settings.paths.eval_cases_path)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        sys.stdout.write(
            json.dumps({"avg_score": report["avg_score"], "passed": report["passed"]}) + "\n"
        )
        return 0

    if args.command == "check-gate":
        operations.verify_evaluation_gate(settings, args.candidate, args.baseline)
        sys.stdout.write("Evaluation gate passed\n")
        return 0

    if args.command == "ablation":
        report = ablation_runner.run_ablation_benchmark(settings)
        sys.stdout.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        return 0

    if args.command == "matrix-benchmark":
        matrix = operations.run_model_matrix_benchmark(settings)
        sys.stdout.write(json.dumps(matrix, ensure_ascii=False, indent=2) + "\n")
        return 0

    if args.command == "dataops-audit":
        audit_report = operations.run_dataops_audit(settings)
        sys.stdout.write(json.dumps(audit_report, ensure_ascii=False, indent=2) + "\n")
        return 0

    if args.command == "mlops-gate":
        ablation_data = (
            json.loads(args.report.read_text(encoding="utf-8"))
            if args.report is not None
            else ablation_runner.run_ablation_benchmark(settings)
        )
        promotion = operations.run_mlops_promotion_gate(settings, ablation_data)
        sys.stdout.write(json.dumps(promotion, ensure_ascii=False, indent=2) + "\n")
        return 0

    if args.command == "ocr-ingest":
        ingested = operations.run_ocr_document_ingestion(
            settings,
            input_path=args.input_path,
            output_path=args.output,
            so_hieu=args.so_hieu,
            ten_van_ban=args.ten_van_ban,
            loai_van_ban=args.loai_van_ban,
        )
        sys.stdout.write(json.dumps(ingested, ensure_ascii=False, indent=2) + "\n")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
