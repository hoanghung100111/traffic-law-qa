# Traffic Law QA

[Tiếng Việt](README.vi.md) · [Documentation Index](docs/index.md) · [Systems Optimization](docs/optimization.md) · [Benchmarks](docs/evaluation.md)

A production-oriented **Vietnamese Traffic Law AI Assistant** grounded in **Law 35/2024/QH15**, **Law 36/2024/QH15**, and **Decree 168/2024/NĐ-CP** (effective `01/01/2025`). Built as a **Strict Hexagonal modular monolith** (`FastAPI` + `Next.js 16` + `Qdrant` + `Redis` + `PostgreSQL` + `Managed LLM APIs`) engineered for legal correctness, low latency, concurrency resilience, and predictable FinOps cost.

---

## 1. Engineering Impact

| Engineering Dimension | Measured / Verified Result | Scope & Status |
|---|---|---|
| **Evidence Retrieval (`Recall@5` / `Grounding`)** | **`47.73% → 88.64%`** (`+40.91 pts`) / **`73.86% → 97.73%`** | **Real Corpus Validated** (`837` chunks, `22` cases) |
| **Compute-Less Routing** | `~70%` of queries resolved without LLM (`Cache` + `OOS` + `EASY` extractive); `Adaptive Thinking` only on `HARD` | **Implemented · Locally Tested** |
| **True Async SSE & Pre-Flush Verification** | TTFT **`742.76 → 41.59 ms`** (`-94.4%` unguarded) / **`319.9 ms`** pre-flush verified; **`0`** hallucinated fines streamed | **Mock Benchmark · Locally Tested** |
| **Lossless Streaming Singleflight** | `100` identical cold SSE streams → **`1` LLM call (`-99%`)**; `100` distinct streams → `302.1 streams/s`; `600`-event replay `100%` byte-identical | **Mock Benchmark · Locally Tested** |
| **Hard-Negative Legal Cache Safety** | Statutory-bracket false hits **`5/6 (83.3%) → 0/6 (0.0%)`** (`semantic_enabled = false` by default) | **Locally Tested** |
| **Managed API FinOps (`100k` req/mo, `30%` LLM)** | **`\$2.78–\$28.80/mo`** (`Qwen3.7/3.8 Flash` or `DeepSeek V4.1 Flash`) vs `\$106.50/mo` flagship baseline | **Cost Model** (`domain/model_registry.py`) |

---

## 2. System Architecture

![System Overview](docs/diagrams/01-system-overview.svg)

- **Strict Hexagonal Isolation:** `domain/`, `ports/`, and `application/` have **zero third-party imports**; verified in CI by AST absolute/relative import checks and DFS cycle detection (`tests/unit/test_architecture_invariants.py`).
- **Managed API + Serverless Cloud Default:** Next.js 16 BFF forwards unbuffered SSE streams to a stateless FastAPI Cloud Run service backed by Qdrant, Direct-VPC Memorystore Redis, bounded PostgreSQL pooling, and isolated Managed LLM APIs (`deepseek/deepseek-flash` primary + `dashscope/qwen3.8-flash` fallback).

---

## 3. Core Optimization Strategies

![Adaptive Inference Cascade](docs/diagrams/02-adaptive-inference-cascade.svg)

- **Compute Less:** 4-tier cascade (`OOS` → deterministic refusal, `EASY` → deterministic extractive, `MEDIUM` → `thinking.type=disabled`, `HARD` → `thinking.type=enabled` with `reasoning_content` stripped).
- **Compute Once:** Versioned L1/L2 exact cache (corpus SHA-256 namespaced) + lossless `AsyncStreamingSingleflight` with monotonic `seq` IDs and `slow_consumer_overflow` isolation.
- **Retrieve Precisely:** Hybrid Dense + BM25 fused via **DBSF**, exact `Điều`/`Khoản` metadata boosting, and an in-memory weighted adjacency graph (`313` cross-references, `< 2 MB` RAM) running Personalized PageRank only for multi-hop queries.
- **Stream Early & Verify Critical Facts:** Native `asyncio` SSE via `litellm.acompletion(stream=True)` (`0` per-stream OS threads) with sentence-boundary pre-flush verification blocking hallucinated fines/points before emission.
- **Optimize Cost & Fail Safely:** Real provider usage accounting (`stream_options.include_usage`), rolling TPM `TokenBudgetTracker`, endpoint-isolated `CircuitBreaker`, and `Idempotency-Key` chat persistence.

Deep dive with mechanisms and trade-offs: **[docs/optimization.md](docs/optimization.md)**.

---

## 4. Benchmark Highlights

![Retrieval Quality Ablation](docs/diagrams/chart-retrieval-ablation.svg)

![Streaming & Concurrency](docs/diagrams/chart-streaming-and-stampede.svg)

![Managed LLM API Monthly Cost](docs/diagrams/chart-finops-monthly-cost.svg)

Full methodology, environment disclosures, and reproduction commands: **[docs/evaluation.md](docs/evaluation.md)**.

---

## 5. Quick Start

```bash
# 1. Install backend dependencies and configure environment
uv sync --locked
cp .env.example .env

# 2. Start the unified FastAPI server
uv run traffic-law-qa serve --role unified --host 0.0.0.0 --port 8000

# 3. Start the Next.js primary UI (separate terminal)
cd frontend && npm ci && npm run build
BACKEND_URL=http://127.0.0.1:8000 npm run start
```

For linting, `mypy`, `pytest` (`>= 80%` coverage), `dataops-audit`, and diagram regeneration, see **[Developer Guide](docs/development.md)**.

---

## 6. Deployment

- **Default Cloud Topology:** Stateless Google Cloud Run v2 (`concurrency = 40`, `max_instances = 10`, Direct VPC Egress to Memorystore Redis, bounded `100`-connection PostgreSQL cluster budget) with `Dockerfile` running `dataops-audit` at build time.
- **Profiles:** Local Dev · Economy Cloud (`min=0`) · Production Cloud (`min=1`) · Optional Self-Hosted GPU (`Configured Only`, excluded from default deployment).

See **[Deployment & Capacity Planning](docs/deployment.md)** and **[Operations & SRE Runbooks](docs/operations.md)**.

---

## 7. Documentation Index

- **[docs/index.md](docs/index.md)** — Master navigation & status taxonomy
- **[docs/architecture.md](docs/architecture.md)** — Hexagonal boundaries, critical path, security & Jev escalation
- **[docs/optimization.md](docs/optimization.md)** — 11 systems optimization mindsets & trade-offs
- **[docs/evaluation.md](docs/evaluation.md)** — Verified benchmarks & FinOps cost matrix
- **[docs/deployment.md](docs/deployment.md)** — Cloud Run capacity model (Little's Law) & Terraform profiles
- **[docs/operations.md](docs/operations.md)** — DataOps/MLOps promotion gates, observability & incident runbooks
- **[docs/development.md](docs/development.md)** — Quality gates, AST invariants & diagram scripts
- **[docs/diagrams/README.md](docs/diagrams/README.md)** — All 8 architecture SVGs + 3 benchmark charts
- **[docs/decisions/](docs/decisions/)** — ADR-0001 through ADR-0006

---

## 8. Limitations & Unverified Scope

- **Live Provider & Cloud Benchmarks Pending:** Live `DEEPSEEK_API_KEY` / `DASHSCOPE_API_KEY` / `OPENAI_API_KEY` quality evaluations on an expanded 100–300 case golden set, `terraform apply`, live Cloud Run ↔ Redis VPC load tests (`k6`), and optional GPU VM benchmarks have **not** been executed locally due to missing cloud/API credentials.
- **Distributed Topology Streaming:** `unified` mode streams incrementally end-to-end; `distributed` mode's `HttpLegalAgentAdapter` currently wraps a completed `/run` response.
- **Semantic Cache Default:** Remains disabled (`semantic_enabled = false`) until corpus-wide false-hit validation completes on real production logs.
