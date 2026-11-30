<div align="center">

# Traffic Law QA — Production Hexagonal Legal RAG System

**Vietnamese Traffic Law Question Answering Platform**
*(Law 35/2024/QH15 · Law 36/2024/QH15 · Decree 168/2024/NĐ-CP)*

**[English](README.md) | [Tiếng Việt](README.vi.md)**

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/Package_Manager-uv-DE5FE9)
![Architecture](https://img.shields.io/badge/Architecture-Hexagonal_(Ports_%26_Adapters)-0A7EA4)
![Mypy Strict](https://img.shields.io/badge/Mypy-strict_(88_files)-2B5B84)
![Tests](https://img.shields.io/badge/Tests-50_passed_(83.5%25_cov)-2EA44F)
![Cloud](https://img.shields.io/badge/Cloud-GCP_Cloud_Run_%2B_Terraform-4285F4?logo=googlecloud&logoColor=white)

</div>

---

## Table of Contents

1. [Executive Overview & Legal Scope](#1-executive-overview--legal-scope)
2. [System Architecture (HLD & Hexagonal LLD)](#2-system-architecture-hld--hexagonal-lld)
3. [Repository Layout & Resource Separation](#3-repository-layout--resource-separation)
4. [RAG Accuracy & Tail-Latency Engineering](#4-rag-accuracy--tail-latency-engineering)
5. [Empirical Benchmarks & Reproducible Ablation Study](#5-empirical-benchmarks--reproducible-ablation-study)
6. [DataOps, MLOps & AIOps / SRE Operations](#6-dataops-mlops--aiops--sre-operations)
7. [Configuration & Environment Reference](#7-configuration--environment-reference)
8. [HTTP API Specification](#8-http-api-specification)
9. [CLI Operations Handbook](#9-cli-operations-handbook)
10. [Security & Reliability Controls](#10-security--reliability-controls)
11. [Local Development, Quality Gates & Cloud Deployment](#11-local-development-quality-gates--cloud-deployment)
12. [Architecture Decision Records (ADRs)](#12-architecture-decision-records-adrs)

---

## 1. Executive Overview & Legal Scope

**Traffic Law QA** is a production-ready, cloud-native Retrieval-Augmented Generation (RAG) and Agentic QA backend for Vietnamese road traffic legislation. It is engineered from first principles to demonstrate:

- **Strict Hexagonal Architecture (Ports & Adapters):** Pure Python standard-library `domain/` layer (`0` external imports), protocol-driven `ports/`, `application/` use cases, single-purpose `adapters/`, and a single composition root (`bootstrap.py`), continuously verified by automated AST architecture tests in CI.
- **Complete Resource Separation:** All configurations (`configs/*.toml`, `configs/sql/*.sql`), prompt templates (`prompts/`), and corpus datasets (`data/*.jsonl`, `data/eval_test_cases.json`) live strictly outside `src/` and are validated fail-fast via Pydantic at startup.
- **Literature-Backed Accuracy & Tail-Latency Optimization:** Incorporates ideas from *LegalBench-RAG*, *Anthropic Contextual Retrieval*, *LegalGraphRAG*, *CRAG*, *Adaptive-RAG*, and *Speculative/Parallel RAG*, raising `Hit@1` **12x** (`4.55% → 54.55%`), `Recall@5` **`+40.91 pts`** (`47.73% → 88.64%`), `Grounding Score` **`73.86% → 95.45%`**, and cutting `Retrieval p95` by **`45.6%`** and multi-hop Agent LLM calls by **`44.4%`**.
- **Full-Lifecycle Ops in One Modular Repo:**
  - **DataOps:** Baidu **Unlimited-OCR / Unlimited-OCR-2** multi-page PDF/image ingestion (`pypdfium2` + magic-byte validation), deterministic legal Markdown chunking, OCR sanitization, and TFDV-style corpus auditing (`837/837` chunks, `313/313` resolved cross-references).
  - **MLOps:** ARES-inspired multi-metric promotion gate with **Bootstrap 95% Confidence Intervals**, SHA-256 provenance manifests, non-destructive blue/green Qdrant collection rollouts, and 4-pillar Google ML Test Score checks.
  - **AIOps / SRE:** Native **Prometheus `/metrics`** exposition and **`/ops/diagnostics`** implementing Google SRE dual-window (`1h`/`5m`) multi-burn-rate SLO alerting (`14.4x PAGE`, `3.0x TICKET`) plus RCACopilot-style deterministic root-cause localization.

### Verified Legal Corpus Scope (`837` Provisions)
| Source File | Document | Type (`loai_van_ban`) | Chunks | Key Coverage |
|---|---|---|---:|---|
| `data/all_chunks_final.jsonl` | Law `35/2024/QH15` (Road Law) & Law `36/2024/QH15` (Road Traffic Order & Safety Law) | `luat` | `507` | Traffic rules, right-of-way, driver age/licensing, vehicle service life |
| `data/nd168_chunks_v5.jsonl` | Decree `168/2024/NĐ-CP` (effective Jan 1, 2025) | `nghi_dinh` | `330` | Monetary fine brackets (`46.36%` of clauses), license point deductions (`dieu_6_khoan_16`, `dieu_7_khoan_13`), `313` cross-references |

---

## 2. System Architecture (HLD & Hexagonal LLD)

### High-Level Component Diagram

```mermaid
flowchart LR
    Client["Next.js BFF / Web Client"] --> MW["Security & Telemetry Middleware<br/>(Request-ID, Body Limit, Headers, RED Metrics)"]
    MW --> HTTP["Driving HTTP Adapters<br/>(/query, /chat/*, /metrics, /ops/diagnostics)"]
    HTTP --> UC["Application Use Cases<br/>(AnswerQuery, RetrieveChunks, RunLegalAgent, ManageChat, IngestLegalDocument)"]
    UC --> DOM["Pure Domain Layer (Stdlib Only)<br/>(QueryClassifier, LegalQueryAnalyzer, StructuralBooster, LegalReferenceGraph,<br/>LegalMarkdownChunker, DataQualityAuditor, MlOpsGate, IncidentDiagnostician)"]
    UC --> PORTS["Abstract Ports (Protocols)"]
    PORTS --> QDRANT["Qdrant Hybrid Search & Safe Indexer<br/>(Dense Cosine + BM25 IDF via RRF)"]
    PORTS --> LLM["LiteLLM & Parallel-Batched LangGraph<br/>(Gemini / OpenAI)"]
    PORTS --> RERANK["Gated Cross-Encoder Reranker<br/>(BAAI/bge-reranker-v2-m3)"]
    PORTS --> OCR["Baidu Unlimited-OCR Adapter<br/>(Qianfan Cloud / vLLM + pypdfium2)"]
    PORTS --> DB["Dual DB Adapter<br/>(Cloud SQL PostgreSQL / Local SQLite)"]
    PORTS --> CACHE["Versioned Fail-Open Cache<br/>(Redis Memorystore / In-Memory TTL)"]
```

### Request Execution Flow (`POST /query`)

```mermaid
sequenceDiagram
    participant C as Client
    participant MW as Security & Telemetry MW
    participant UC as AnswerQueryUseCase
    participant CACHE as AnswerCachePort
    participant RET as RetrieveChunksUseCase
    participant AG as LangGraphAgentAdapter
    participant TEL as TelemetryAggregator

    C->>MW: POST /query {query}
    MW->>UC: execute(query)
    UC->>CACHE: get(canonical_key)
    alt Cache Hit
        CACHE-->>UC: Cached Answer
    else Cache Miss
        UC->>UC: QueryClassifier (keywords -> dense cosine)
        alt simple_legal
            UC->>RET: Analyze -> Hybrid RRF -> StructuralBoost -> GatedRerank -> ReferenceGraph
            RET-->>UC: Grounded Ranked Chunks
        else complex_legal
            UC->>AG: Decompose -> Parallel Retrieve -> Single-Pass Batch Grade/Rewrite -> Synthesize
            AG-->>UC: Synthesized Answer + Citations
            Note over UC,AG: On upstream LLM error -> deterministic fallback to RetrieveChunksUseCase
        end
        UC->>CACHE: put(canonical_key, answer)
    end
    UC->>TEL: record_rag_outcome(class, cache_hit, citations, stage_timings)
    MW->>TEL: record_http_request(status, duration_ms)
    MW-->>C: 200 JSON {answer, citations, latency_ms, stage_timings_ms} + X-Request-Id
```

### Enforced Dependency Direction (`tests/unit/test_architecture_invariants.py`)

| Layer | Allowed Internal Imports | Third-Party Libraries | Responsibility |
|---|---|---|---|
| `domain/` | `domain` only | **None (Python 3.11 stdlib only)** | Business entities, value objects, math/scoring, graph, chunking, SRE/RCA rules |
| `ports/` | `domain`, `ports` | **None (stdlib only)** | Abstract `Protocol` contracts for inbound & outbound boundaries |
| `application/` | `domain`, `ports`, `application` | **None (stdlib only)** | Use-case orchestration, stage timing instrumentation, ownership checks |
| `adapters/` | `domain`, `ports`, `adapters` | Infrastructure SDKs (`fastapi`, `psycopg`, `qdrant-client`, `litellm`, `fastembed`, `pypdfium2`, etc.) | Technical implementations (never imports `application` or `config`) |
| `bootstrap.py` & `rag_wiring.py` | All layers | Wiring factories | Sole Composition Root supporting `unified` & `distributed` deployment roles |
| `cli.py` | `bootstrap`, `operations`, `ablation_runner`, `config` | `uvicorn` | Thin CLI argument parser |

---

## 3. Repository Layout & Resource Separation

```text
traffic-law-qa/
├── pyproject.toml                  # Single source of truth: uv, ruff, strict mypy, pytest-cov
├── uv.lock                         # Locked deterministic dependency graph (147 packages)
├── .python-version                 # Pinned Python 3.11
├── Dockerfile                      # Multi-stage non-root (UID 10001) container built from uv.lock
├── .env.example                    # Environment variable template (zero real secrets)
├── README.md & README.vi.md        # Bilingual system & operations documentation
├── configs/                        # PURE CONFIGURATION & DDL RESOURCES (zero .py files)
│   ├── app.toml                    # Server, deployment mode, CORS, rate limits, cache, DB, paths
│   ├── inference.toml              # LiteLLM generation, agent loop bounds, reranking
│   ├── embedding.toml              # Provider (local_torch | fastembed | litellm | http), batch size
│   ├── retriever.toml              # Hybrid RRF, boosting weights, graph expansion, rerank gate
│   ├── classifier.toml             # Intent thresholds, prototypes, keyword rules
│   ├── legal_lexicon.toml          # Colloquial->statutory lexicon, vehicle articles, OCR repair rules
│   ├── ocr.toml                    # Baidu Unlimited-OCR / Unlimited-OCR-2 endpoint & batching config
│   ├── ops.toml                    # DataOps bounds, MLOps gate thresholds, SRE multi-burn-rate SLOs
│   ├── eval_gate.json              # Legacy regression baseline gate
│   └── sql/                        # sqlite_chat_schema.sql & postgres_chat_schema.sql
├── prompts/                        # PURE PROMPT & RESPONSE RESOURCES
│   ├── agent/                      # decomposer.txt, grader.txt, rewriter.txt, synthesizer.txt, batch_grader.txt, batch_rewriter.txt
│   ├── ocr_legal_markdown.txt      # Structured Vietnamese legal OCR prompt for Baidu Unlimited-OCR
│   └── responses.toml              # Externalized fallback & legal disclaimer templates
├── data/                           # PURE CORPUS & BENCHMARK DATA RESOURCES
│   ├── all_chunks_final.jsonl      # 507 provisions (Laws 35/2024/QH15 & 36/2024/QH15)
│   ├── nd168_chunks_v5.jsonl       # 330 provisions (Decree 168/2024/NĐ-CP)
│   └── eval_test_cases.json        # 24 verified golden benchmark cases with expected_chunk_ids
├── infra/                          # CLOUD PRODUCTION INFRASTRUCTURE AS CODE
│   ├── cloudbuild.yaml             # Quality-gated (ruff, mypy, dataops-audit, pytest) Docker build
│   └── terraform/                  # main.tf (Cloud Run v2, Secret Manager, least-privilege SA) & terraform.tfvars.example
├── docs/decisions/                 # Architecture Decision Records (ADR-0001 through ADR-0004)
├── src/traffic_law_qa/             # Hexagonal Python backend package
├── frontend/ & web/                # Next.js BFF proxy UI & static web client
└── tests/                          # Unit, AST architecture, security/BOLA, integration tests (50 tests)
```

---

## 4. RAG Accuracy & Tail-Latency Engineering

Four concrete domain failure modes were identified by profiling the 837-chunk corpus and solved using research-backed techniques (detailed in [ADR-0003](docs/decisions/0003-accuracy-and-latency-optimizations.md)):

1. **Colloquial-to-Statutory Vocabulary Gap (*Anthropic Contextual Retrieval*, 2024):**
   - `LegalQueryAnalyzer` expands everyday Vietnamese phrasing (*"vượt đèn đỏ"*, *"kẹp 3"*, *"bằng lái"*, *"không gương"*) into statutory terms (*"không chấp hành hiệu lệnh của đèn tín hiệu giao thông"*, *"chở theo từ 03 người trở lên"*, *"giấy phép lái xe"*) loaded from `configs/legal_lexicon.toml`.
   - Penalty/point-deduction intent routes directly to `LegalSource.NGHI_DINH`, eliminating double-fallback Qdrant queries and cutting `Retrieval p95` by **`45.6%`**.
2. **Cross-Vehicle & Substring BM25 Pollution:**
   - Articles `6/13` (automobiles), `7/14` (motorcycles), and `8/16/19` (*"xe máy chuyên dùng"* — specialized machinery sharing the substring *"xe máy"*) use ~90% identical violation wording.
   - `StructuralBooster` applies ratio-preserving score normalization (`score / max_score`) followed by configurable boosts/penalties for vehicle alignment, explicit `Điều`/`Khoản`/`Số hiệu` citations, fine-bracket presence, and Article `18` driver-license violations.
3. **Decoupled Monetary Fines & License Point Deductions (*LegalGraphRAG*):**
   - In Decree `168/2024/NĐ-CP`, fine amounts reside in clauses `1–11` while license point deductions reside in terminal clauses (`dieu_6_khoan_16`, `dieu_7_khoan_13`).
   - `LegalReferenceGraph` + O(1) `InMemoryCorpusLookupAdapter` automatically link primary fine clauses to their corresponding point-deduction clauses and `_p1/_p2` split siblings without requiring an external graph database.
4. **Tail-Latency & Token-Cost Optimization (*CRAG*, *Adaptive-RAG*, *Speculative/Parallel RAG*):**
   - **Confidence-Gated Reranking (`GatedRerankerAdapter`):** Skips Cross-Encoder inference when top-1 margin exceeds `fast_exit_margin = 0.25`.
   - **Parallel-Batched Agent (`LangGraphAgentAdapter`):** Fetches all decomposed sub-questions concurrently via `ThreadPoolExecutor` and collapses `K` sequential grading/rewriting LLM calls into single-pass batched JSON prompts (`batch_grader.txt`, `batch_rewriter.txt`).
   - **Canonical Query Caching:** Unicode NFC + lowercase + punctuation normalization increases exact-match cache hit rates safely without semantic collision risks.

---

## 5. Empirical Benchmarks & Reproducible Ablation Study

> All metrics below are **actual measured results** obtained directly from this repository. Reproduction commands are provided for independent verification.

### 5.1. 4-Stage Real-Corpus Retrieval Ablation (`837` Chunks)

- **Command:** `uv run traffic-law-qa ablation`
- **Conditions:** Full `837`-chunk corpus indexed in Qdrant (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` quantized ONNX dense + `Qdrant/bm25` sparse RRF), evaluated on all `22` verified legal cases (`top_k = 5`, Decree `168/2024/NĐ-CP` + Laws `35, 36/2024/QH15`).

| RAG Pipeline Stage | Hit@1 | Recall@5 | MRR@5 | nDCG@5 | Grounding Score | Retrieval p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **0. Baseline Hybrid RRF** *(Dense + BM25)* | `4.55%` | `47.73%` | `0.2076` | `0.2731` | `73.86%` | `189.00` |
| **1. + Contextual Query Expansion & Penalty Routing** | `4.55%` | `68.18%` | `0.3447` | `0.4237` | `88.64%` | `102.93` |
| **2. + Structural Vehicle & Citation Booster** | **`54.55%`** | **`88.64%`** | **`0.6985`** | **`0.7301`** | **`95.45%`** | `108.77` |
| **3. + Bidirectional Reference Graph (`dieu_7_k13` / `dieu_6_k16`)** | **`54.55%`** | **`88.64%`** | **`0.6985`** | **`0.7301`** | **`95.45%`** | **`102.82`** |
| **Net Improvement (Stage 3 vs. Baseline)** | **`+50.00 pts (12x)`** | **`+40.91 pts`** | **`+0.4909 (3.36x)`** | **`+0.4570 (2.67x)`** | **`+21.59 pts`** | **`-45.60%`** |

### 5.2. Multi-Hop Complex Agent Latency & LLM Call Ablation

- **Conditions:** `3` decomposed sub-questions with `1` CRAG rewrite cycle (`2` failing sub-questions rewritten and re-retrieved), measured over real Qdrant retrieval + `250 ms` simulated provider RTT per LLM call.

| Agent Architecture | LLM Calls / Query | Total Latency (ms) | Reduction |
|---|---:|---:|---|
| **Legacy Sequential LangGraph Loop** | `9` | `2,582.33` | Baseline |
| **Parallel Retrieval + Single-Pass Batched Agent** | **`5`** | **`1,574.06`** | **`-44.44%` LLM calls · `-39.04%` latency** |

### 5.3. Live HTTP Framework Overhead Benchmark (`Uvicorn`)

- **Conditions:** `30` requests, `concurrency = 5`, cache disabled, local Uvicorn HTTP server backed by in-memory deterministic vector/LLM ports over real corpus payloads (measures HTTP + middleware + Hexagonal orchestration overhead, *not* external cloud LLM RTT):
  - **Successes:** `30/30` (`0` errors) in `0.307 s`
  - **End-to-End HTTP Latency:** `p50 = 29.73 ms`, `p95 = 140.33 ms`, `p99 = 145.09 ms`

---

## 6. DataOps, MLOps & AIOps / SRE Operations

Grounded in **Google ML Test Score** (*Breck et al.*), **Google TFDV**, **Stanford ARES** (*NAACL 2024*), **Google SRE Workbook Ch. 6**, and **Microsoft RCACopilot** (*EuroSys*) — see [ADR-0004](docs/decisions/0004-dataops-mlops-aiops-observability.md).

### 6.1. DataOps Pipeline (Ingestion, OCR & Hygiene)
- **Baidu Unlimited-OCR / Unlimited-OCR-2 Ingestion (`traffic-law-qa ocr-ingest`):**
  - `DocumentPageLoaderAdapter` verifies raw magic bytes (`%PDF-`, PNG, JPEG, WEBP) and size ceilings before rasterizing multi-page PDFs via `pypdfium2`.
  - `BaiduUnlimitedOcrAdapter` calls Baidu Qianfan Cloud (`unlimited-ocr-2`) or self-hosted `vLLM/SGLang` (`baidu/Unlimited-OCR`) via OpenAI-compatible multimodal chat completions.
  - `LegalMarkdownChunker` deterministically extracts `Chương`, `Mục`, `Điều`, `Khoản`, fine ranges (`muc_phat_tu`/`muc_phat_den`), and cross-references (`referenced_dieu`) into canonical `.jsonl`.
- **Automated Corpus Audit (`traffic-law-qa dataops-audit`, enforced in CI & Cloud Build):**
  - Automatically repairs known OCR typos (`configs/legal_lexicon.toml [ocr_normalizations]`) and verifies volume, fine coverage, chunk length bounds, and cross-reference integrity.
  - **Verified Corpus Status:** `passed: true` · `837` chunks (`507` statute, `330` decree) · `46.36%` fine coverage · **`313/313` resolved references (`0` unresolved)** · `0` length anomalies.

### 6.2. MLOps Governance (Multi-Metric Promotion Gate)
- **Command:** `uv run traffic-law-qa mlops-gate [--report ablation.json]`
- Enforces simultaneous thresholds in `configs/ops.toml [mlops_gate]` (`Recall@5 >= 0.80`, `MRR@5 >= 0.60`, `nDCG@5 >= 0.65`, `Grounding >= 0.88`, `Retrieval p95 <= 500 ms`), computes **Bootstrap 95% Confidence Intervals**, binds corpus + config SHA-256 hashes, and evaluates all **4 Google ML Test Score pillars** (`data_validation`, `model_evaluation`, `infrastructure_reproducibility`, `production_monitoring`) before returning `PROMOTE` or `BLOCK`.
- Non-destructive blue/green indexing: `QdrantIndexWriterAdapter` refuses `--recreate` and rejects existing collection names.

### 6.3. AIOps & SRE Observability
- **`GET /metrics`:** Native Prometheus exposition format exporting `traffic_law_qa_http_requests_total`, `traffic_law_qa_http_errors_total`, `traffic_law_qa_rate_limited_total`, `traffic_law_qa_availability_burn_rate{window="long|short"}`, `traffic_law_qa_latency_ms{quantile="0.5|0.95|0.99"}`, and `traffic_law_qa_rag_zero_citation_ratio`.
- **`GET /ops/diagnostics`:** Computes **Google SRE Dual-Window Error Budget Burn Rates** (`1h` long window / `5m` short window = `1:12` ratio; `14.4x` triggers `PAGE`, `3.0x` triggers `TICKET`) and executes an RCACopilot-inspired fault-localization tree (`UPSTREAM_LLM_DEGRADATION`, `VECTOR_STORE_LATENCY_OR_OUTAGE`, `RETRIEVAL_CORPUS_DRIFT`, `TRAFFIC_ABUSE_SPIKE`) with redacted, human-verifiable runbook actions.

---

## 7. Configuration & Environment Reference

Every parameter is externalized in `configs/*.toml` and overridable via environment variables (`.env.example`) with fail-fast Pydantic validation at startup:

| Subsystem | Config File | Key Environment Variables | Production Cloud Target |
|---|---|---|---|
| **Runtime & Server** | `configs/app.toml` | `DEPLOYMENT_MODE` (`unified` \| `distributed`), `HOST`, `PORT` | Unified Cloud Run container (`1` hop) or 4-service topology |
| **LLM Generation** | `configs/inference.toml` | `LITELLM_MODEL`, `GEMINI_API_KEY`, `OPENAI_API_KEY` | LiteLLM (`gemini/gemini-2.0-flash-lite`, `temp=0.0`, `timeout=30s`) |
| **Dense Embeddings** | `configs/embedding.toml` | `EMBEDDING_PROVIDER` (`fastembed` \| `litellm` \| `local_torch` \| `http`), `EMBEDDING_MODEL_NAME` | ONNX CPU (`FastEmbed`), Cloud API (`LiteLLM`), or `AITeamVN/Vietnamese_Embedding` |
| **Hybrid RAG & Boost** | `configs/retriever.toml`, `configs/legal_lexicon.toml` | `QDRANT_URL`, `QDRANT_KEY`, `QDRANT_COLLECTION`, `SPARSE_MODEL_NAME` | Qdrant Cloud (`Dense Cosine + BM25 IDF` via `RRF`) + Reference Graph |
| **Cross-Encoder Rerank** | `configs/inference.toml`, `configs/retriever.toml` | `RERANKING_ENABLED`, `RERANKER_MODEL_NAME` | Confidence-gated `BAAI/bge-reranker-v2-m3` (`fast_exit_margin=0.25`) |
| **Document OCR** | `configs/ocr.toml` | `BAIDU_OCR_ENDPOINT_URL`, `BAIDU_OCR_MODEL`, `BAIDU_OCR_API_KEY` | Baidu **Unlimited-OCR-2** (Qianfan Cloud) or self-hosted `vLLM/SGLang` |
| **Chat Database** | `configs/app.toml` | `DB_BACKEND` (`postgres` \| `sqlite`), `DATABASE_URL`, `CHAT_DB_PATH` | Cloud SQL / Neon / Supabase PostgreSQL (`psycopg` v3) |
| **Answer Cache** | `configs/app.toml` | `CACHE_BACKEND` (`redis` \| `memory` \| `disabled`), `REDIS_URL`, `CACHE_VERSION` | Memorystore Redis or per-instance TTL cache (fail-open) |
| **Ops & SLO Policy** | `configs/ops.toml` | Configured via TOML (`[dataops]`, `[mlops_gate]`, `[slo]`) | CI/CD DataOps/MLOps gates + SRE Burn-Rate alerting |
| **Security & Auth** | `configs/app.toml` | `GOOGLE_CLIENT_ID`, `INTERNAL_AUTH_MODE` (`google` \| `none`), `RATE_LIMIT_ENABLED` | Google OAuth2 ID Token + Cloud Run IAM OIDC + Rate Limiter |

---

## 8. HTTP API Specification

| Method & Path | Auth | Description |
|---|---|---|
| `GET /health` | Public | Liveness probe (`{"status": "ok"}`) |
| `GET /ready` | Public | Readiness probe (`{"status": "ready"}`) |
| `GET /metrics` | Ops | Prometheus exposition format telemetry (`text/plain; version=0.0.4`) |
| `GET /ops/diagnostics` | Ops | Dual-window SRE burn-rate & RCACopilot incident diagnosis JSON |
| `POST /query` | Public (Rate-Limited) | Grounded legal QA returning `answer`, `query_class`, `cache_hit`, `citations`, `latency_ms`, `stage_timings_ms` |
| `GET /chat/sessions` & `/chat/sessions/page` | Google OAuth2 Bearer | List / keyset-paginate caller-owned chat sessions (`Cache-Control: no-store`) |
| `POST /chat/sessions` | Google OAuth2 Bearer | Create a user-scoped session (`201 Created`) |
| `PATCH /chat/sessions/{id}` · `DELETE /chat/sessions/{id}` | Google OAuth2 Bearer | Rename or cascade-delete caller-owned session (`404` on IDOR) |
| `GET /chat/sessions/{id}/messages` & `/page` | Google OAuth2 Bearer | List / keyset-paginate chronological messages |
| `POST /chat/sessions/{id}/messages` | Google OAuth2 Bearer (Rate-Limited) | Execute fresh RAG answer and persist user+assistant exchange atomically |
| `POST /encode` · `/retrieve` · `/run` | Internal IAM | Internal role endpoints when running in `distributed` microservice mode |

**Sample `POST /query` Response:**
```json
{
  "query": "vượt đèn đỏ xe máy bị phạt bao nhiêu",
  "answer": "• Điều 7 Khoản 7 — 168/2024/NĐ-CP: phạt từ 4,000,000 đến 6,000,000 VND\n  ...",
  "query_class": "simple_legal",
  "cache_hit": false,
  "citations": ["Điều 7 Khoản 7 — 168/2024/NĐ-CP"],
  "latency_ms": 102.82,
  "stage_timings_ms": {
    "cache_ms": 0.18,
    "classify_ms": 0.06,
    "retrieve_ms": 102.51,
    "generate_ms": 0.0,
    "total_ms": 102.82
  }
}
```

---

## 9. CLI Operations Handbook

All operational workflows run deterministically via `uv run traffic-law-qa <command>`:

```bash
# Start HTTP server (unified single-container or distributed microservice role)
uv run traffic-law-qa serve --role unified --host 0.0.0.0 --port 8000

# DataOps: Transcribe scanned legal PDF/images via Baidu Unlimited-OCR into canonical JSONL
uv run traffic-law-qa ocr-ingest scan_nd168.pdf \
  --so-hieu "168/2024/NĐ-CP" \
  --ten-van-ban "NGHỊ ĐỊNH 168/2024/NĐ-CP" \
  --loai-van-ban nghi_dinh \
  --output data/ingested_nd168.jsonl

# DataOps: Enforce TFDV-style corpus schema, OCR hygiene & cross-reference audit
uv run traffic-law-qa dataops-audit

# DataOps: Print deterministic SHA-256 provenance manifest for corpus + embedding config
uv run traffic-law-qa manifest

# DataOps: Validate corpus or index into a brand-new Qdrant collection (--recreate is forbidden)
uv run traffic-law-qa index --validate-only
QDRANT_COLLECTION=traffic_law_vn_v1 uv run traffic-law-qa index

# MLOps: Run reproducible 4-stage ablation study & multi-metric promotion gate
uv run traffic-law-qa ablation
uv run traffic-law-qa mlops-gate

# Performance & Evaluation: Measure live p50/p95/p99 latency or score a live gateway
uv run traffic-law-qa latency --url http://127.0.0.1:8000/query --count 30 --concurrency 5
uv run traffic-law-qa eval --gateway-url http://127.0.0.1:8000 --output data/eval_results.json
uv run traffic-law-qa check-gate data/eval_results.json data/baseline_results.json
```

---

## 10. Security & Reliability Controls

- **Zero Hardcoded Secrets:** Credentials live strictly in `.env` (local) or **Google Secret Manager** (Cloud Run); `.env*` and `*.tfvars` are blocked by `.gitignore` and `.dockerignore`.
- **Object-Level Authorization (Anti-IDOR / BOLA):** Every read/write/delete in `PostgresChatRepository` and `SqliteChatRepository` scopes SQL queries by `(id, user_id)` derived from verified Google OAuth2 ID tokens, returning `404` on cross-user access attempts.
- **Input & File Hardening:** Strict Pydantic `extra="forbid"` rejects mass assignment (`422`), `16 KiB` JSON body cap (`413`), and `DocumentPageLoaderAdapter` verifies raw binary magic bytes (`%PDF-`, PNG, JPEG, WEBP) rather than trusting file extensions.
- **Abuse & Header Defense:** Per-IP/per-user sliding-window rate limiting (`429` + `Retry-After`), `Cache-Control: no-store` on `/chat/*` & `/ops/*`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, strict `CSP`, sanitized error handlers (zero stack traces leaked), and non-root Docker runtime (`UID 10001`).
- **Anti-Hallucination Legal Grounding:** Empty or rejected retrieval evidence returns externalized Vietnamese legal disclaimers without invoking generative synthesis; upstream LLM outages fall back cleanly to verified extractive citations.

---

## 11. Local Development, Quality Gates & Cloud Deployment

### Local Setup & Automated Quality Gate
```bash
# 1. Install exact locked environment
uv sync --locked

# 2. Run the full Backend Quality Gate (identical to .github/workflows/ci.yml)
uv lock --check
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run traffic-law-qa dataops-audit
uv run pytest --cov=traffic_law_qa --cov-fail-under=80

# 3. Run Frontend Next.js Quality Gate
cd frontend && npm ci && npm run test:integration && npm run build
```

### Google Cloud Run Production Deployment (Terraform + Secret Manager)
1. **Build & Verify Immutable Candidate Image:** Submit `infra/cloudbuild.yaml` to Cloud Build (runs `ruff`, `mypy`, `dataops-audit`, and `pytest --cov` before pushing to Artifact Registry).
2. **Provision Secrets in Google Secret Manager:** Create `traffic-law-gemini-api-key`, `traffic-law-qdrant-api-key`, and `traffic-law-database-url`.
3. **Configure & Apply Terraform (`infra/terraform/main.tf`):**
   ```bash
   cp infra/terraform/terraform.tfvars.example infra/terraform/terraform.tfvars
   # Fill in project_id, image_digest (sha256:...), qdrant_url, google_client_id
   cd infra/terraform
   terraform init
   terraform plan -out=tfplan
   terraform apply tfplan
   ```

---

## 12. Architecture Decision Records (ADRs)

- [ADR-0001: Hexagonal Ports-and-Adapters Modular Architecture](docs/decisions/0001-hexagonal-modular-architecture.md)
- [ADR-0002: Cloud Inference, Hybrid RAG, Reranking, and Dual-Database Strategy](docs/decisions/0002-cloud-inference-rag-and-storage.md)
- [ADR-0003: Literature-Driven RAG Accuracy & Tail-Latency Optimization](docs/decisions/0003-accuracy-and-latency-optimizations.md)
- [ADR-0004: Big-Tech Grounded DataOps, MLOps Promotion Gate, and SRE/AIOps Observability](docs/decisions/0004-dataops-mlops-aiops-observability.md)
