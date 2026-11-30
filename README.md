# Traffic Law QA — Production Hexagonal RAG Backend

Production-grade Vietnamese Traffic Law Question Answering system (**Luật Trật tự, an toàn giao thông đường bộ & Nghị định 168/2024/NĐ-CP**) architected with **Hexagonal Architecture (Ports & Adapters)**, strict **Resource Separation**, **Hybrid Dense-Sparse RAG + Cross-Encoder Reranking**, **LiteLLM Cloud Inference**, dual **PostgreSQL / SQLite** persistence, per-stage **Latency Telemetry**, and **Google Cloud Run** Infrastructure-as-Code.

---

## 1. Architecture Overview

```mermaid
flowchart LR
    Client["Next.js / Web Client"] --> MW["Security & Telemetry Middleware<br/>(Request-ID, Headers, Rate Limit)"]
    MW --> HTTP["Driving HTTP Adapters<br/>(/query, /chat/*, /health, /ready)"]
    HTTP --> UC["Application Use Cases<br/>(AnswerQuery, RetrieveChunks, RunLegalAgent, ManageChat)"]
    UC --> DOM["Pure Domain Layer (Stdlib Only)<br/>(QueryClassifier, SourceRouter, LegalAnswerFormatter, Scorer)"]
    UC --> PORTS["Abstract Ports (Protocols)"]
    PORTS --> QDRANT["Qdrant Cloud Adapter<br/>(Dense + BM25 RRF Hybrid Search)"]
    PORTS --> LLM["LiteLLM & LangGraph Adapters<br/>(Gemini / OpenAI + Bounded Rewrites)"]
    PORTS --> RERANK["Cross-Encoder Reranker<br/>(BAAI/bge-reranker-v2-m3)"]
    PORTS --> DB["PostgreSQL / SQLite Adapter<br/>(User-Scoped Sessions & Keyset Pagination)"]
    PORTS --> CACHE["Redis / Memory Cache Adapter<br/>(Versioned Fail-Open Exact Cache)"]
```

### Strict Dependency Rule (Enforced by AST CI Tests)
- **`domain/`**: 100% Python standard library. Zero framework, database, HTTP, or ML SDK imports.
- **`ports/`**: Pure `Protocol` contracts defining inbound and outbound boundaries.
- **`application/`**: Orchestrates business flows and stage-level latency measurement using only `domain` and `ports`.
- **`adapters/`**: Single-purpose technical implementations (`postgres`, `sqlite`, `redis`, `qdrant`, `litellm`, `torch`, `fastembed`, `langgraph`, `google-auth`, `fastapi`).
- **`bootstrap.py`**: The sole Composition Root wiring ports and adapters for either **Unified Cloud Run mode** (single container, zero internal network hops) or **Distributed mode** (`gateway`, `retriever`, `embedder`, `agent`).

---

## 2. Repository Layout & Resource Separation

All non-code resources (configurations, SQL schemas, prompts, datasets, secrets) live strictly outside `src/` and are validated fail-fast at startup via Pydantic:

```text
traffic-law-qa/
├── pyproject.toml                  # Single source of truth for uv, ruff, strict mypy, pytest-cov
├── uv.lock                         # Locked deterministic dependency graph
├── Dockerfile                      # Multi-stage non-root container built from uv.lock
├── .env.example                    # Environment override template (zero real secrets)
├── configs/                        # Externalized configuration & SQL DDL resources
│   ├── app.toml                    # Server, rate limits, CORS, cache, DB backend, paths
│   ├── inference.toml              # LiteLLM model/timeouts/tokens, agent bounds, reranking
│   ├── embedding.toml              # Embedding provider (local_torch | litellm | http), batching
│   ├── retriever.toml              # Qdrant hybrid RRF parameters, BM25 model, source prototypes
│   ├── classifier.toml             # Intent routing threshold, prototypes, keyword rules
│   ├── eval_gate.json              # Regression quality gate thresholds
│   └── sql/                        # sqlite_chat_schema.sql & postgres_chat_schema.sql
├── prompts/                        # Externalized LLM prompts & Vietnamese fallback responses
│   ├── agent/                      # decomposer.txt, grader.txt, rewriter.txt, synthesizer.txt
│   └── responses.toml              # Grounded fallback messages (zero magic strings in code)
├── data/                           # Legal corpus JSONL & evaluation benchmark dataset
│   ├── all_chunks_final.jsonl      # Normalized Traffic Law provisions
│   ├── nd168_chunks_v5.jsonl       # Decree 168/2024/NĐ-CP fine & penalty provisions
│   └── eval_test_cases.json        # Ground-truth legal QA benchmark cases
├── infra/                          # Production Cloud deployment definitions
│   ├── cloudbuild.yaml             # Quality-gated image build & Artifact Registry publish
│   └── terraform/                  # Cloud Run v2, Secret Manager, least-privilege IAM, Redis
├── docs/decisions/                 # Architecture Decision Records (ADRs)
├── src/traffic_law_qa/             # Hexagonal Python package
│   ├── domain/
│   ├── ports/
│   ├── application/
│   ├── adapters/
│   ├── config/
│   ├── bootstrap.py
│   └── cli.py
├── frontend/ & web/                # Next.js proxy UI & static web client
└── tests/
    ├── unit/                       # Fast zero-I/O Domain, Use Case & AST Architecture tests
    └── integration/                # HTTP API, SQLite/Postgres, Security/BOLA & CLI tests
```

---

## 3. Configuration Reference (LiteLLM, Embedding, Rerank, RAG, DB)

Change models, thresholds, or backing services via `configs/*.toml` or environment variables without modifying any `.py` file:

| Subsystem | Config File | Key Environment Overrides | Production Cloud Target |
|---|---|---|---|
| **LLM Synthesis** | `configs/inference.toml` | `LITELLM_MODEL`, `GEMINI_API_KEY`, `OPENAI_API_KEY` | Gemini 2.0 Flash-Lite / OpenAI via LiteLLM (`timeout=30s`, `temp=0.0`) |
| **Embeddings** | `configs/embedding.toml` | `EMBEDDING_PROVIDER` (`fastembed` \| `litellm` \| `local_torch` \| `http`), `EMBEDDING_MODEL_NAME` | ONNX CPU (`FastEmbed`), Cloud API (`LiteLLM`), or `AITeamVN/Vietnamese_Embedding` |
| **Legal Lexicon & Boost** | `configs/legal_lexicon.toml`, `configs/retriever.toml` | Configured via externalized TOML tables | Colloquial expansion, vehicle separation (`xe_may` vs `oto` vs `xe_may_chuyen_dung`), reference graph |
| **Reranking** | `configs/inference.toml`, `configs/retriever.toml` | `RERANKING_ENABLED` (`true` \| `false`), `RERANKER_MODEL_NAME` | Confidence-gated `BAAI/bge-reranker-v2-m3` Cross-Encoder (`fast_exit_margin = 0.25`) |
| **Hybrid RAG** | `configs/retriever.toml` | `QDRANT_URL`, `QDRANT_KEY`, `QDRANT_COLLECTION`, `SPARSE_MODEL_NAME` | Qdrant Cloud (`Dense Cosine + BM25 IDF` fused via `RRF`) |
| **Document OCR (DataOps)** | `configs/ocr.toml` | `BAIDU_OCR_ENDPOINT_URL`, `BAIDU_OCR_MODEL`, `BAIDU_OCR_API_KEY` | Baidu **Unlimited-OCR / Unlimited-OCR-2** (Qianfan Cloud or local `vLLM/SGLang`) |
| **Chat Database** | `configs/app.toml` | `DB_BACKEND` (`postgres` \| `sqlite`), `DATABASE_URL`, `CHAT_DB_PATH` | Cloud SQL / Neon / Supabase PostgreSQL (`psycopg` v3) |
| **Answer Cache** | `configs/app.toml` | `CACHE_BACKEND` (`redis` \| `memory` \| `disabled`), `REDIS_URL`, `CACHE_VERSION` | Memorystore Redis or per-instance TTL cache (fail-open) |
| **Security** | `configs/app.toml` | `GOOGLE_CLIENT_ID`, `INTERNAL_AUTH_MODE` (`google` \| `none`), `RATE_LIMIT_ENABLED` | Google OAuth2 ID Token + Sliding-Window Rate Limiter |

---

## 4. API Endpoints & Stage-Level Latency Telemetry

### Public & Operational Endpoints
- `GET /health` — Liveness check (`{"status": "ok"}`).
- `GET /ready` — Readiness probe (`{"status": "ready"}`).
- `GET /metrics` — Native **Prometheus Exposition Format** counters, latency quantiles, SRE error-budget burn rates, and RAG zero-citation drift gauge.
- `GET /ops/diagnostics` — **SRE Multi-Window Burn-Rate & RCACopilot Incident Triage JSON** (`HEALTHY | TICKET | PAGE`, fault localization, and redacted runbook actions).
- `POST /query` — Grounded Vietnamese traffic law QA with per-stage latency breakdown:

```json
{
  "query": "vượt đèn đỏ xe máy bị phạt bao nhiêu",
  "answer": "• Điều 7 Khoản 3 — 168/2024/NĐ-CP: phạt từ 800,000 đến 1,000,000 VND\n  ...",
  "query_class": "simple_legal",
  "cache_hit": false,
  "citations": ["Điều 7 Khoản 3 — 168/2024/NĐ-CP"],
  "latency_ms": 14.82,
  "stage_timings_ms": {
    "cache_ms": 0.21,
    "classify_ms": 0.08,
    "retrieve_ms": 14.41,
    "generate_ms": 0.0,
    "total_ms": 14.82
  }
}
```

### Authenticated User Chat Endpoints (`Authorization: Bearer <Google_ID_Token>`)
- `GET /chat/sessions` & `GET /chat/sessions/page?limit=30&cursor=...`
- `POST /chat/sessions`
- `PATCH /chat/sessions/{session_id}`
- `DELETE /chat/sessions/{session_id}`
- `GET /chat/sessions/{session_id}/messages` & `GET /chat/sessions/{session_id}/messages/page?limit=50&cursor=...`
- `POST /chat/sessions/{session_id}/messages`

---

## 5. Quickstart, CLI Operations & Quality Gate (`uv`)

`uv` is the single toolchain for Python environment, dependency locking, CLI execution, and CI checks.

```bash
# 1. Install locked runtime + dev dependencies
uv sync --locked

# 2. Validate legal corpus integrity & generate SHA-256 provenance manifest
uv run traffic-law-qa index --validate-only
uv run traffic-law-qa manifest

# 3. Index corpus into a fresh Qdrant collection (non-destructive blue/green rollout)
QDRANT_COLLECTION=traffic_law_vn_v1 uv run traffic-law-qa index

# 4. Start Unified Production API server
uv run traffic-law-qa serve --role unified --host 0.0.0.0 --port 8000

# 5. Measure p50 / p95 / p99 tail latency & per-stage averages (redacts query/answer content)
uv run traffic-law-qa latency --url http://127.0.0.1:8000/query --count 30 --concurrency 5

# 6. Run evaluation benchmark, regression gate & reproducible 4-stage ablation study
uv run traffic-law-qa eval --gateway-url http://127.0.0.1:8000 --output data/eval_results.json
uv run traffic-law-qa check-gate data/eval_results.json data/baseline_results.json
uv run traffic-law-qa ablation

# 7. Run DataOps Baidu Unlimited-OCR ingestion, corpus hygiene audit & MLOps gate (see ADR-0004)
uv run traffic-law-qa ocr-ingest scan_nd168.pdf --so-hieu "168/2024/NĐ-CP" --ten-van-ban "NGHỊ ĐỊNH 168/2024/NĐ-CP" --loai-van-ban nghi_dinh --output data/ingested_nd168.jsonl
uv run traffic-law-qa dataops-audit
uv run traffic-law-qa mlops-gate
```

### Empirical Accuracy & Tail-Latency Ablation (`837` Real Legal Chunks)

Reproducible end-to-end on the `837`-chunk corpus (`507` Statute chunks from Laws `35/2024/QH15` & `36/2024/QH15` + `330` Decree `168/2024/NĐ-CP` chunks) via `uv run traffic-law-qa ablation` (see [ADR-0003](docs/decisions/0003-accuracy-and-latency-optimizations.md)):

| RAG Pipeline Stage | Hit@1 | Recall@5 | MRR@5 | nDCG@5 | Grounding Score | Retrieval p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **0. Baseline Hybrid RRF** (`Dense + BM25`) | `4.55%` | `47.73%` | `0.2076` | `0.2731` | `73.86%` | `189.00` |
| **1. + Contextual Query Expansion & Penalty Routing** | `4.55%` | `68.18%` | `0.3447` | `0.4237` | `88.64%` | `102.93` |
| **2. + Structural Vehicle & Citation Booster** | **`54.55%`** | **`88.64%`** | **`0.6985`** | **`0.7301`** | **`95.45%`** | `108.77` |
| **3. + Bidirectional Reference Graph (`dieu_7_k13` / `dieu_6_k16`)** | **`54.55%`** | **`88.64%`** | **`0.6985`** | **`0.7301`** | **`95.45%`** | **`102.82`** |

- **Multi-Hop Complex Agent Optimization (`LangGraphAgentAdapter`):** Parallel `ThreadPoolExecutor` retrieval + single-pass batched JSON grading/rewriting cuts LLM round-trips by **`44.44%`** (`9 → 5` calls on 3-sub-question rewrite flows) and reduces agent wall-clock latency by **`39.04%`**.

### Automated Quality Gate
```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest --cov=traffic_law_qa --cov-fail-under=80
```

---

## 6. Cloud Production Deployment (Google Cloud Run + Terraform)

1. **Build & Verify Candidate Image (`infra/cloudbuild.yaml`):**
   Runs `uv lock --check`, `ruff`, `mypy src`, and `pytest --cov` inside Cloud Build before publishing an immutable image to Artifact Registry.
2. **Provision Cloud Infrastructure (`infra/terraform/main.tf`):**
   - Copy `infra/terraform/terraform.tfvars.example` to `infra/terraform/terraform.tfvars` (git-ignored).
   - Store `GEMINI_API_KEY`, `QDRANT_KEY`, and `DATABASE_URL` in **Google Secret Manager**.
   - Deploy Cloud Run pinned by `image_digest` (`sha256:...`) under a dedicated least-privilege Service Account (`traffic-law-qa-runtime`).

```bash
cd infra/terraform
terraform init
terraform plan -out=tfplan
terraform apply tfplan
```

---

## 7. Security & Reliability Controls Summary

- **Zero Hardcoded Secrets:** Secrets injected exclusively via environment / Secret Manager; `.env` and `*.tfvars` blocked by `.gitignore` and `.dockerignore`.
- **Object-Level Authorization (Anti-BOLA/IDOR):** Every SQL statement in `PostgresChatRepository` and `SqliteChatRepository` scopes mutations and reads by `(id, user_id)` derived from verified Google OAuth2 ID tokens.
- **Anti-Hallucination Legal Grounding:** When retrieved provisions are empty or rejected by relevance grading, the system returns deterministic Vietnamese legal disclaimers without invoking generative synthesis.
- **Abuse & Payload Protection:** Strict Pydantic `extra="forbid"` schemas, `16 KiB` body limit (`413`), sliding-window per-IP/per-user rate limiting (`429` + `Retry-After`), `Cache-Control: no-store` on `/chat/*`, `CSP` / `X-Frame-Options: DENY` / `nosniff` headers, and non-root container execution (`UID 10001`).
