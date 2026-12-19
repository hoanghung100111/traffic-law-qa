# Traffic Law QA

[Tiếng Việt](README.vi.md) · [Documentation Index](docs/index.md) · [Systems Optimization](docs/optimization.md) · [Evaluation & Benchmarks](docs/evaluation.md)

**Traffic Law QA** is a production-engineered **Vietnamese Road Traffic Law AI System** grounded in **Law 35/2024/QH15**, **Law 36/2024/QH15**, and **Decree 168/2024/NĐ-CP** (effective `01/01/2025`). Beyond retrieval accuracy, the project is architected to solve real **AI Systems, Performance, Distributed Concurrency, Cloud Infrastructure, and FinOps** bottlenecks — proving every design decision with source code, automated invariants, and reproducible benchmarks.

---

## 1. Engineering Impact (Verified Highlights)

| Dimension | Before / Baseline | After / Optimized | Evidence & Scope |
|---|---|---|---|
| **Evidence Retrieval (`Recall@5` / `Grounding`)** | `47.73%` / `73.86%` | **`88.64%` (`+40.91 pts`) / `97.73%` (`+23.87 pts`)** | **Real Corpus** (`837` chunks, `22` cases · [evaluation.md](docs/evaluation.md)) |
| **Streaming `TTFT`** *(240 ms 6-token decode)* | `742.76 ms` (`ratio 0.9999`) | **`41.59 ms` (`-94.4%`)** unguarded · **`319.9 ms`** pre-flush verified | **Mock Benchmark** ([baseline](benchmarks/baseline_metrics.json) vs [optimized](benchmarks/optimized_metrics.json)) |
| **100-Way Cold-Miss SSE Stampede** | `100` duplicate LLM calls | **`1` LLM call (`-99.0%`)** · `100` distinct streams: `302.1 streams/s` | **Mock Benchmark** ([v3_managed_api_benchmark.json](benchmarks/v3_managed_api_benchmark.json)) |
| **Lossless Streaming & Pre-Flush Safety** | Silent queue drop & post-stream verify | **`600`-event replay `100%` byte-identical** · **`0`** hallucinated fines streamed | **Locally Tested** (`test_v3_lossless_verified_and_usage.py`) |
| **Hard-Negative Semantic Cache False Hits** | `5 / 6` (`83.33%`) wrong bracket hits | **`0 / 6` (`0.00%`)** (`semantic_enabled = false` by default) | **Locally Tested** ([baseline](benchmarks/baseline_metrics.json) vs [optimized](benchmarks/optimized_metrics.json)) |
| **Managed API FinOps (`100k` req/mo, `30%` LLM)** | `\$106.50/mo` (flagship model) | **`\$2.78–\$28.80/mo`** (`Qwen3.7/3.8 Flash` or `DeepSeek V4.1 Flash`) | **Cost Model** (`domain/model_registry.py` · `2026-12-13`) |

---

## 2. System Architecture

![System Overview](docs/diagrams/01-system-overview.svg)

- **Strict Hexagonal Modular Monolith:** `domain/`, `ports/`, and `application/` contain **zero third-party imports** — enforced in CI via AST (absolute + relative) import rules and DFS cycle detection (`tests/unit/test_architecture_invariants.py`).
- **End-to-End Unbuffered Async Path:** Next.js 16 BFF (`/api/query/stream` raw `ReadableStream` with UTF-8 split-chunk decoding) → FastAPI native `asyncio` SSE (`0` OS threads per stream) → Managed LLM APIs (`deepseek/deepseek-flash` primary + `dashscope/qwen3.8-flash` isolated fallback).

---

## 3. Engineering Decisions & Optimization Strategies

![Adaptive Inference Cascade](docs/diagrams/02-adaptive-inference-cascade.svg)

| Engineering Thinking | Problem → Engineering Decision → Mechanism | Impact & Evidence |
|---|---|---|
| **Compute Less** | Calling an LLM for every query wastes ~70% of latency/cost → 4-tier cascade (`Cache` / `OOS` / `EASY` extractive = `0` LLM calls; `MEDIUM` = `thinking.type=disabled`; `HARD` = `thinking.type=enabled`, stripping `reasoning_content`) | Avoids LLM on ~70% traffic; no thinking latency tax on `MEDIUM` (`query_classifier.py`, `litellm_generation_adapter.py`) |
| **Compute Once** | Viral traffic spikes trigger `N` duplicate cold LLM calls → L1 LRU + L2 Redis exact cache (corpus SHA-256 namespaced) + lossless `AsyncStreamingSingleflight` with monotonic `seq` | `100` identical SSE streams → **`1` LLM call (`-99%`)**; `600`-event stream `100%` lossless (`streaming_singleflight.py`) |
| **Retrieve Precisely** | Pure vector search misses exact `Điều`/`Khoản` & cross-references → Hybrid Dense + BM25 fused via **DBSF**, metadata boosting, and in-memory Personalized PageRank (`313` refs) | **`Recall@5` `47.73% → 88.64%`**, **`Grounding` `73.86% → 97.73%`** on real `837`-chunk corpus |
| **Process Selectively** | Bloated context increases prefill latency & distraction → Deduplicated context capped at `2,400` tokens, direct parent/sibling lookup before PPR, score-gated reranking | Cuts input tokens & skips unnecessary graph/reranker work (`legal_answer_verifier.py`) |
| **Process Concurrently** | Thread-per-stream HTTP routers exhaust OS threads under load → Native `asyncio` SSE via `litellm.acompletion(stream=True)` + parallel retrieval + `BoundedPostgresPool` | **`0` per-stream HTTP threads**; `302.1 streams/s` on `100` concurrent mock streams (`query_router.py`) |
| **Stream Early** | Full-answer buffering caused `742.76 ms` TTFT → End-to-end unbuffered SSE + sentence-boundary pre-flush verifier + `AbortController` / `aclose()` upstream cancellation | TTFT **`-94.4%`** unguarded (`41.59 ms`); pre-flush verifier blocks hallucinated fines before emission (`async_stream_orchestrator.py`) |
| **Reuse Resources** | External graph DB adds network hops for small static law corpus → Weighted adjacency list in RAM (`< 2 MB`), persistent HTTP/DB pools, static system prompt at byte `0` for prefix cache | Sub-ms graph traversal; `~25%` input-token cache savings on repeated prefixes (`legal_reference_graph.py`) |
| **Scale on Demand** | Stateful instances break horizontal scaling & exhaust DB pools → Stateless Cloud Run v2 (`conc=40, max=10`), Direct VPC Redis, `<= 100` cluster DB conns, ASGI admission semaphore (`64`) | Predictable horizontal scaling without unbounded queues (`infra/terraform/main.tf`, `middleware.py` — **Configured Only**) |
| **Optimize Cost** | Flagship models & fake `len(deltas)` token counts distort spend → Versioned `ModelEndpointSpec` registry, real `stream_options.include_usage` accounting, `TokenBudgetTracker` (TPM cap) | **`\$2.78–\$28.80/mo`** @ `100k` req/mo (`30%` LLM) vs `\$106.50/mo` flagship (`model_registry.py`, `token_budget.py`) |
| **Fail Safely** | Dead primary endpoints or retries cause outages & duplicate chats → Endpoint-isolated `CircuitBreaker` (`api_base=None` for cloud fallback), extractive fallback, `Idempotency-Key` dedup | Zero cross-provider URL leakage; zero duplicate messages on retry (`circuit_breaker.py`, `chat_router.py`) |
| **Verify Critical Facts** | Cosine similarity conflates BAC/speed/vehicle tiers → Statutory-bracket cache partition guards (`semantic_enabled=false`), pre-flush numerical/citation check, build-time `dataops-audit` | Hard-negative false cache hits **`83.3% → 0.0%`**; `0` unresolved corpus cross-references (`semantic_cache.py`) |

### Key Architectural Trade-offs (Why X, Not Y?)

- **Why not call an LLM for every query?** Direct fine lookups (`EASY`) and out-of-scope queries (`OOS`) are deterministic; avoiding LLM calls eliminates hallucination risk, cuts median latency to single-digit ms, and saves ~70% of API spend. *Breaks down if query classification thresholds drift — mitigated by conformal calibration.*
- **Why Singleflight in addition to Caching?** Caching only helps *after* the first response completes; `AsyncStreamingSingleflight` coalesces simultaneous cold-miss requests *in flight* so `100` concurrent users trigger `1` LLM call instead of `100`. *Trade-off: in-process only; cross-replica stampedes require Redis Pub/Sub.*
- **Why an In-Memory Weighted Adjacency List instead of Neo4j?** The full legal corpus is `837` chunks (`313` directed references, `< 2 MB` RAM). Keeping it in memory eliminates network RTT, connection management, and paid DB hosting. *Revisit only if the corpus grows by >100× or requires dynamic multi-tenant graph mutations.*
- **Why Native `asyncio` instead of Thread-Per-Request?** SSE connections are long-lived and I/O-bound; native `asyncio` multiplexes `100+` streams on `1` event loop with `0` extra OS threads per stream, reducing memory footprint and enabling immediate upstream `aclose()` on client disconnect.
- **Why does True Streaming cut TTFT without cutting total decode time?** Streaming removes *buffering wait* so users read the first token in ~42 ms (or first verified sentence at ~320 ms) while autoregressive generation continues; total E2E duration remains bounded by provider decode speed.
- **Why Managed LLM API instead of a 24/7 Self-Hosted GPU?** At `100k` queries/month (`30%` LLM), Managed API costs **`\$2.78–\$28.80/mo`**, whereas a single `24/7` NVIDIA L4 VM costs `~\$550–\$700/mo`. Self-hosted GPU (and engine-level PagedAttention/Continuous Batching) only breaks even above `~3.5M` queries/month or strict air-gapped residency.
- **Why Cloud Run instead of Kubernetes?** Stateless Cloud Run delivers horizontal autoscaling, scale-to-zero, Direct VPC Egress, and zero control-plane ops overhead. Kubernetes is unjustified until load tests prove custom GPU scheduling or multi-service topologies are required.
- **Why must Autoscaling pair with Provider Quota & Admission Control?** Scaling Cloud Run from `1 → 10` replicas does **not** raise upstream LLM provider RPM/TPM quotas — without `TokenBudgetTracker`, `RedisSlidingWindowRateLimiter`, and ASGI admission semaphores, autoscaling amplifies `429` retry storms.
- **Why can high Semantic Similarity still return the wrong legal answer?** Two queries differing only in alcohol concentration (`0.25` vs `0.4 mg/L`) or speed bracket have cosine similarity `> 0.96` yet fall under different fine tiers in Decree 168/2024. Hence `semantic_enabled = false` by default and strict statutory-bracket partition guards are mandatory.
- **Why Hexagonal Architecture + Modular Monolith?** Enforces clean domain isolation (`0` framework imports in `domain/`/`application/`) for fast unit testing (`84` tests in `~17 s`) without paying distributed microservice network latency or serialization overhead.

---

## 4. Performance & Cost Benchmarks

> **Measurement Transparency:** Retrieval metrics run on the **real `837`-chunk corpus** (`22` golden cases). Streaming, singleflight, and concurrency sweeps run **locally against deterministic timed async mocks** (`Python 3.11.9`, Windows) and are **never** presented as live cloud RTT or physical GPU throughput.

![Retrieval Quality Ablation](docs/diagrams/chart-retrieval-ablation.svg)

![Streaming & Concurrency](docs/diagrams/chart-streaming-and-stampede.svg)

![Managed LLM API Monthly Cost](docs/diagrams/chart-finops-monthly-cost.svg)

Full tables, raw JSON links, and reproduction commands: **[docs/evaluation.md](docs/evaluation.md)**.

---

## 5. Cloud Deployment, Scalability & Cost Engineering

![Cloud Infrastructure & Scalability](docs/diagrams/06-cloud-infrastructure.svg)

- **Standardized Container & IaC (`Dockerfile` + `infra/terraform/main.tf` — *Configured Only*):** Multi-stage Docker build bundles verified `.jsonl` corpus artifacts and runs `dataops-audit` at image build time; Terraform provisions Cloud Run v2 (`1–2 vCPU`, `1–2 GiB`, explicit `concurrency = 40`, `max_instances = 10`), Direct VPC Egress (`PRIVATE_RANGES_ONLY`) to Memorystore Redis, least-privilege IAM, and Secret Manager.
- **Capacity Model (Little's Law $L = \lambda \cdot W$):** With estimated mixed service time $W_{\text{avg}} \approx 0.389\text{ s}$ (`45%` cache, `10%` OOS, `25%` EASY, `20%` LLM), `concurrency = 40` at `70%` headroom yields a theoretical I/O ceiling of `~72 RPS/replica` *(bounded in practice by upstream LLM RPM/TPM quotas, not Cloud Run CPU)*. Cluster PostgreSQL pool is strictly capped at `10 instances × 10 conns = 100 max connections`.
- **Cold Start vs Warm Instance Trade-off:** **Economy Cloud** (`min=0, max=4`, `~\$15–\$35/mo`) minimizes idle spend via scale-to-zero; **Production Cloud** (`min=1, max=10`, `~\$95–\$380/mo`) eliminates cold starts for latency-sensitive traffic.
- **Managed API vs Self-Hosted GPU:** Default production architecture uses **Managed LLM APIs** (we do *not* claim self-hosted Speculative Decoding or PagedAttention on managed endpoints). An optional `vLLM`/`SGLang` GPU profile (`infra/gpu/`) is checked in as **Configured Only** for future `> 3.5M req/mo` or air-gapped deployments.

Full capacity calculations and SRE runbooks: **[docs/deployment.md](docs/deployment.md)** · **[docs/operations.md](docs/operations.md)**.

---

## 6. Quick Start

```bash
# 1. Install locked backend dependencies and configure environment
uv sync --locked
cp .env.example .env

# 2. Start the unified FastAPI server
uv run traffic-law-qa serve --role unified --host 0.0.0.0 --port 8000

# 3. Start the Next.js primary UI (separate terminal)
cd frontend && npm ci && npm run build
BACKEND_URL=http://127.0.0.1:8000 npm run start
```

Linting, `mypy`, `pytest` (`>= 80%` coverage), `dataops-audit`, and diagram/doc quality gates: **[docs/development.md](docs/development.md)**.

---

## 7. Documentation

- **[docs/index.md](docs/index.md)** — Master Diátaxis navigation, status taxonomy & consolidation log
- **[docs/architecture.md](docs/architecture.md)** — Hexagonal boundaries, critical path, security & Jev escalation
- **[docs/optimization.md](docs/optimization.md)** — Deep dive into all 11 engineering optimization mindsets
- **[docs/evaluation.md](docs/evaluation.md)** — Verified benchmarks, raw JSON artifacts & FinOps model
- **[docs/deployment.md](docs/deployment.md)** — Cloud Run capacity planning, profiles & Terraform hardening
- **[docs/operations.md](docs/operations.md)** — DataOps/MLOps promotion gates, observability & SRE runbooks
- **[docs/development.md](docs/development.md)** — CI quality gates, AST invariants & diagram regeneration
- **[docs/diagrams/README.md](docs/diagrams/README.md)** — All 8 editorial SVGs + 3 data-driven benchmark charts
- **[docs/decisions/](docs/decisions/)** — Architecture Decision Records (ADR-0001 through ADR-0006)

---

## 8. Limitations & Unverified Scope

- **Live API & Cloud Validation Pending:** Real-provider quality/latency sweeps (`DEEPSEEK_API_KEY`, `DASHSCOPE_API_KEY`, `OPENAI_API_KEY`) on an expanded 100–300 case Vietnamese legal dataset, `terraform apply`, live Cloud Run ↔ Redis VPC load tests (`k6`), and optional GPU VM benchmarks have **not** been run locally due to missing cloud/API credentials.
- **Distributed Mode Streaming:** `unified` mode streams incrementally end-to-end; `distributed` mode's `HttpLegalAgentAdapter` currently wraps a completed `/run` JSON response.
- **Semantic Cache Default:** Remains disabled (`semantic_enabled = false`) until corpus-wide false-hit validation completes against real production query logs.
