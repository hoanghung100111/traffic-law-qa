# Architecture Diagrams & Reproducible Benchmark Charts

All 11 SVGs in this directory are generated deterministically from [scripts/generate_diagrams_and_charts.py](../../scripts/generate_diagrams_and_charts.py) and checked-in JSON artifacts under `benchmarks/`.

```bash
uv run python scripts/generate_diagrams_and_charts.py
```

## Architecture Diagrams (8)

| Diagram | Focus | File |
|---|---|---|
| **01. System Overview** | End-to-end C4 boundaries & Hexagonal monolith | [01-system-overview.svg](01-system-overview.svg) |
| **02. Adaptive Inference Cascade** | OOS / EASY / MEDIUM / HARD + Adaptive Thinking | [02-adaptive-inference-cascade.svg](02-adaptive-inference-cascade.svg) |
| **03. Data Ingestion & Retrieval** | Offline DataOps vs Online Hybrid DBSF + PPR | [03-data-ingestion-and-retrieval.svg](03-data-ingestion-and-retrieval.svg) |
| **04. Latency Optimization** | Before vs After (Streaming, Async I/O, Singleflight) | [04-latency-optimization.svg](04-latency-optimization.svg) |
| **05. Streaming Singleflight** | Lossless monotonic-seq fan-out & slow-consumer isolation | [05-streaming-singleflight.svg](05-streaming-singleflight.svg) |
| **06. Cloud Infrastructure** | Stateless Cloud Run + Direct VPC Redis + Managed APIs | [06-cloud-infrastructure.svg](06-cloud-infrastructure.svg) |
| **07. Cost Optimization** | 5-layer FinOps funnel (`Cost per Correct Answer`) | [07-cost-optimization.svg](07-cost-optimization.svg) |
| **08. DataOps & MLOps** | Audit → Shadow Index → Promotion Gate → Rollback | [08-dataops-mlops-reliability.svg](08-dataops-mlops-reliability.svg) |

## Reproducible Benchmark Charts (3)

| Chart | Data Source | File |
|---|---|---|
| **Retrieval Quality Ablation** | Real `837`-chunk corpus (`data/eval_test_cases.json`) | [chart-retrieval-ablation.svg](chart-retrieval-ablation.svg) |
| **Streaming TTFT & 100-Way Concurrency** | `baseline_metrics.json`, `optimized_metrics.json`, `v3_managed_api_benchmark.json` | [chart-streaming-and-stampede.svg](chart-streaming-and-stampede.svg) |
| **Managed LLM API Monthly Cost** | `v3_managed_api_benchmark.json` + `domain/model_registry.py` | [chart-finops-monthly-cost.svg](chart-finops-monthly-cost.svg) |
