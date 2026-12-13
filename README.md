# Traffic Law QA

**Grounded Vietnamese Road Traffic Law Question Answering Platform**
*(Law 35/2024/QH15 · Law 36/2024/QH15 · Decree 168/2024/NĐ-CP · Effective Jan 1, 2025)*

**[English](README.md) | [Tiếng Việt](README.vi.md)**

---

## 1. Overview & Problem Statement

Vietnamese road traffic law inquiries are sensitive to exact statutory distinctions: the same offense (e.g., running a red light or alcohol concentration) carries `3x–5x` different fines and license-point deductions across vehicle types, BAC brackets, speed tiers, and effective dates. Standard RAG pipelines suffer from slow multi-call agent loops, buffered SSE streaming, semantic cache collisions across fine brackets, and unverified LLM number hallucinations.

**Traffic Law QA** addresses these failure modes with a **Hexagonal (Ports & Adapters) modular monolith** (`FastAPI` + `Next.js` BFF) over `837` verified statutory chunks (`507` Law + `330` Decree `168/2024/NĐ-CP`, `313` resolved cross-references).

---

## 2. Key Capabilities & Implementation Status

| Capability | Summary | Status |
|---|---|---|
| **4-Tier Inference Cascade** | `Out-of-Scope` guard -> `Easy` deterministic extractive (`0` LLM calls) -> `Medium` single-pass synthesis (`1` LLM call) -> `Hard` deterministic-split + score-graded agent (`1` LLM call) | **Implemented & Locally Validated** |
| **True Unbuffered SSE Streaming (`v1`)** | Live upstream token streaming (`progress → metadata → delta → done/error`) via bounded `asyncio.Queue(32)` + Next.js `ReadableStream` proxy + UTF-8-safe client parser + immediate upstream cancellation on Stop/disconnect | **Implemented & Experimentally Validated** |
| **Hybrid Retrieval (`DBSF` + Booster + Selective `PPR`)** | Qdrant `DBSF` dense+BM25 fusion -> ratio-normalized `StructuralBooster` -> `O(1)` direct lookup on explicit `Điều+Khoản` or `<0.4 ms` 6-step `HippoRAG-2` Personalized PageRank | **Implemented & Experimentally Validated** |
| **Deterministic Legal Verifier** | `<statutory_evidence>` prompt-injection isolation, static-prefix-first prompt ordering, cited article & VND fine entailment checks, `01/01/2025` temporal notices for pre-2025 Decree `100` queries | **Implemented & Locally Validated** |
| **Tiered Caching, Singleflight & Reliability** | L1 LRU + L2 Redis exact cache with `±10%` TTL jitter, corpus-digest namespace invalidation, `SingleflightCoalescer`, `CircuitBreaker`, `BoundedPostgresPool`, distributed Redis rate limiter, ASGI admission bulkhead (`503` + `Retry-After`) | **Implemented & Locally Validated** |
| **Opt-in Bracket-Guarded Semantic Cache** | Partitions by `(vehicle, so_hieu, dieu, khoan, fine, points, bac_tier, speed_tier, engine_cc_tier, temporal_marker, aggravating_flags)` with bounded LRU partitions (`semantic_enabled = false` by default for legal safety) | **Implemented (Disabled by Default)** |
| **Primary Frontend (`frontend/`) & Fallback (`web/`)** | Next.js BFF + React Legal Research UI (Light/Dark theme, memoized legal Markdown, accessible modal dialogs, Stop/Retry, `Idempotency-Key` chat persistence). `web/` is a lightweight zero-build static fallback served by FastAPI `/` | **Implemented & Integration Tested** |
| **Cloud Run + Direct VPC & Self-Hosted GPU Profiles** | Terraform Cloud Run v2 + Memorystore Redis Direct VPC Egress (`infra/terraform/main.tf`); `vLLM` (`AWQ + FP8 KV`) & `SGLang` (`RadixAttention + optional EAGLE-3`) serving manifests (`infra/gpu/`) | **Configured** *(Not deployed to live GCP/GPU)* |

---

## 3. Architecture Overview

<p align="center">
  <img src="docs/diagrams/hexagonal-architecture.svg" alt="Hexagonal Legal RAG Architecture" width="100%"/>
</p>

- **Backend (`src/traffic_law_qa/`):** Strict Hexagonal isolation (`domain/` and `ports/` and `application/` have `0` third-party imports; verified by AST relative-import and DFS cycle-freedom tests in `tests/unit/test_architecture_invariants.py`).
- **Frontend (`frontend/` — Primary UI):** Next.js App Router BFF forwarding `/api/query/stream` as an unbuffered byte stream and `/api/chat/*` with Google OAuth2 Bearer + `Idempotency-Key` protection.
- **Diagram-as-Code (`docs/diagrams/d2/`):** C4 System Context, Hexagonal Boundaries, True Streaming Sequence, Retrieval/PPR Pipeline, and Cloud Run VPC Deployment in D2 format (see [`docs/diagrams/README.md`](docs/diagrams/README.md)).

---

## 4. Verified Local Benchmark Results

> **Measurement Disclosure:** Retrieval ablation runs on the real `837`-chunk corpus (`22` golden cases). Streaming & stampede benchmarks run locally on Python `3.11.9` (Windows) against a deterministic `240 ms` (`6 tokens × 40 ms`) streamed LLM mock (`benchmarks/run_production_benchmark.py`). Live cloud provider RTT and physical GPU throughput are **not** claimed here.

| Metric | Baseline | Optimized | Measured Delta | Scope |
|---|---:|---:|---:|---|
| **Retrieval `Recall@5` / `Grounding`** (`DBSF + Booster + PPR`) | `47.73%` / `73.86%` | **`88.64%` / `97.73%`** | **`+40.91 pts` / `+23.87 pts`** | Real `837`-chunk corpus |
| **Streaming `TTFT`** *(240 ms 6-token decode)* | `742.76 ms` (`ratio 0.9999`) | **`43.01 ms`** (`ratio 0.1743`) | **`-94.21%` TTFT** | Local mocked stream |
| **20-Way Cold-Miss Stampede LLM Calls** | `20` calls | **`1` call (`19` coalesced)** | **`-95.0%` duplicate calls** | `SingleflightCoalescer` |
| **100-Way Async SSE Streaming** *(identical vs distinct, 210 ms mock + pre-flush verifier)* | `100` calls / risk of post-stream hallucination | **Identical: `1` call (`-99%`) · Distinct: `100` calls (`302.1 streams/s`) · `0` leaked fines** | **Lossless (`600` events) + Pre-flush verified** | `AsyncStreamingSingleflight` + `LegalAnswerVerifier` |
| **Hard-Negative Semantic Cache False Hits** *(6 statutory bracket pairs)* | `5 / 6` (`83.33%`) | **`0 / 6` (`0.00%`)** | **`100%` eliminated** | Local hard-negative suite |

---

## 5. Technology Stack

- **Backend:** Python 3.11, FastAPI, Uvicorn, Pydantic v2, LiteLLM, LangGraph, Qdrant Client, FastEmbed, Redis, Psycopg v3, `uv`.
- **Frontend:** Next.js 16 (App Router BFF), React 19, native `ReadableStream` + `TextDecoder` SSE client.
- **Infrastructure & Ops:** Docker multi-stage build (with build-time `dataops-audit`), Terraform (GCP Cloud Run v2 + Direct VPC Egress + Secret Manager), Prometheus `/metrics`, k6 open-loop load tests, `vLLM` / `SGLang` GPU profiles.

---

## 6. Quick Start

```bash
# 1. Install locked backend dependencies
uv sync --locked
cp .env.example .env

# 2. Verify corpus integrity and run backend quality gates
uv run traffic-law-qa dataops-audit
uv run ruff check . && uv run ruff format --check .
uv run mypy src
uv run pytest --cov=traffic_law_qa --cov-fail-under=80

# 3. Start unified API server
uv run traffic-law-qa serve --role unified --host 0.0.0.0 --port 8000

# 4. Run Next.js primary frontend (separate terminal)
cd frontend && npm ci && npm run build && npm run test:integration
BACKEND_URL=http://127.0.0.1:8000 npm run start
```

---

## 7. Deployment & Operations

- **Default Production Topology:** Unified stateless Cloud Run container (`Dockerfile` bundles verified `.jsonl` corpus + runs `dataops-audit` at build time; `GET /ready` verifies corpus + Qdrant health).
- **Zero-Downtime Corpus / Embedding Upgrades:** Index into a versioned shadow collection (`QDRANT_COLLECTION=traffic_law_vn__...`), pass `uv run traffic-law-qa mlops-gate`, and swap live alias atomically with `uv run traffic-law-qa switch-alias`.
- **Pagination Cursors:** `CursorCodec` uses URL-safe base64 JSON with strict scope, ISO-timezone, and format validation by default, with optional HMAC-SHA256 signing (`signing_secret`) when tamper-proof cursors are required.

---

## 8. Documentation Index

- **Architecture & Decisions:** [`docs/decisions/`](docs/decisions/) (ADR-0001 through [ADR-0006](docs/decisions/0006-true-streaming-guarded-distributed-cache-and-legal-verifier.md)) · [`docs/diagrams/README.md`](docs/diagrams/README.md)
- **System Audit & Refactoring:** [`docs/optimization/system-audit.md`](docs/optimization/system-audit.md) · [`docs/optimization/refactoring-report.md`](docs/optimization/refactoring-report.md) · [`docs/optimization/review-findings.md`](docs/optimization/review-findings.md)
- **Benchmarks & Cloud/FinOps:** [`docs/optimization/v3-managed-api-and-streaming.md`](docs/optimization/v3-managed-api-and-streaming.md) · [`docs/optimization/v2-capacity-finops-and-gpu.md`](docs/optimization/v2-capacity-finops-and-gpu.md) · [`docs/optimization/bottleneck-analysis-and-benchmarks.md`](docs/optimization/bottleneck-analysis-and-benchmarks.md) · [`docs/optimization/cloud-gpu-cost-and-capacity.md`](docs/optimization/cloud-gpu-cost-and-capacity.md)
- **SRE Runbooks & Rollback:** [`docs/optimization/sre-runbooks-and-deployment.md`](docs/optimization/sre-runbooks-and-deployment.md)
- **Jev Classification Guide:** [`docs/jev-classification.md`](docs/jev-classification.md)

---

## 9. Known Limitations & Planned Work

- **Live Cloud & GPU Benchmarks Not Run Locally:** Terraform apply, live GCP Cloud Run–Redis VPC connectivity, real `GEMINI_API_KEY` tail-latency sweeps, and physical NVIDIA L4 `vLLM`/`SGLang`/`EAGLE-3` throughput benchmarks require cloud/GPU credentials and have not been executed in this local environment.
- **Distributed Topology Streaming:** `unified` mode streams tokens incrementally end-to-end; in `distributed` mode, `HttpLegalAgentAdapter.stream_complex_query` still wraps a completed `/run` JSON response (streaming `/run/stream` is planned for distributed deployments).
- **Playwright Browser E2E:** Next.js BFF integration tests (`node --test`) verify streaming, UTF-8 chunk splitting, auth, and `Idempotency-Key` forwarding; full headless Playwright viewport/screenshot E2E tests are planned in CI.
- **Semantic Cache Default:** Remains `false` by default until corpus-wide false-hit validation is run against real production query logs.
