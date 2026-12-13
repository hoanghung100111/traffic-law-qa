# System Architecture

Traffic Law QA is a **modular monolith** following **Strict Hexagonal Architecture (Ports & Adapters)**, designed to answer Vietnamese road traffic law queries grounded in **Law 35/2024/QH15**, **Law 36/2024/QH15**, and **Decree 168/2024/NĐ-CP** (effective `01/01/2025`).

![System Overview](diagrams/01-system-overview.svg)

---

## 1. Strict Hexagonal Boundaries (CI-Enforced)

Dependency direction is verified automatically on every commit by AST inspection (both absolute and relative imports) plus DFS cycle detection in `tests/unit/test_architecture_invariants.py`:

| Layer | Directory | Allowed Dependencies | Responsibility |
|---|---|---|---|
| **Domain** | `src/traffic_law_qa/domain/` | Python 3.11 stdlib + `domain` only | Legal analyzer, DBSF/booster, reference graph PPR, conformal classifier, semantic cache guards, `LegalAnswerVerifier`, `ModelEndpointSpec`, `TokenBudgetTracker`, circuit breaker |
| **Ports** | `src/traffic_law_qa/ports/` | stdlib + `domain` + `ports` | `typing.Protocol` interfaces (`TextGenerationPort`, `ChunkRetrievalPort`, `AnswerCachePort`, `ChatRepositoryPort`, `RateLimiterPort`) |
| **Application** | `src/traffic_law_qa/application/` | stdlib + `domain` + `ports` + `application` | `AnswerQueryUseCase`, `RetrieveChunksUseCase`, `AsyncStreamingSingleflight`, `async_stream_orchestrator`, chat session use cases |
| **Adapters** | `src/traffic_law_qa/adapters/` | External libs + `domain` + `ports` + `adapters` | FastAPI routers/middleware, LiteLLM async adapter, LangGraph agent, Qdrant hybrid search, Redis/Memory cache, PostgreSQL pool, SQLite |
| **Composition Root** | `bootstrap.py`, `rag_wiring.py` | All layers | Sole place where concrete adapters are wired into application use cases |

---

## 2. End-to-End Critical Request Path

```text
Browser (Next.js App Router)
  └─► Next.js BFF (/api/query/stream unbuffered ReadableStream proxy)
        └─► FastAPI SecurityTelemetryMiddleware (16 KiB limit, admission semaphore, correlation ID)
              └─► QueryRouter (POST /query/stream — native asyncio SSE, zero per-stream OS threads)
                    └─► AnswerQueryUseCase.execute_stream_async()
                          ├─► 1. L1 LRU / L2 Redis Exact Cache (corpus-SHA256 namespaced)
                          ├─► 2. LegalQueryAnalyzer (vehicle, BAC/speed/cc tier, temporal marker, injection)
                          ├─► 3. AsyncStreamingSingleflight (lossless monotonic-seq coalescing)
                          ├─► 4. 4-Tier Adaptive Classifier (OOS / EASY / MEDIUM / HARD)
                          ├─► 5. Hybrid Retrieval (Dense + BM25 → DBSF → Structural Boost → Direct Sibling / PPR)
                          ├─► 6. Managed LLM API via LiteLLM acompletion (Adaptive Thinking + include_usage)
                          └─► 7. Pre-Flush Sentence-Boundary LegalAnswerVerifier → SSE delta / done
```

---

## 3. Adaptive 4-Tier Routing & Jev Escalation

![Adaptive Inference Cascade](diagrams/02-adaptive-inference-cascade.svg)

1. **Out-of-Scope (OOS):** Deterministic refusal (`0` LLM calls).
2. **EASY (`SIMPLE_LEGAL`):** Direct deterministic extractive answer rendered from top grounded `Điều`/`Khoản` + structured fine/point fields (`0` LLM calls).
3. **MEDIUM (`COMPLEX_LEGAL`):** Parallel multi-aspect retrieval + single-pass synthesis via `deepseek/deepseek-flash` with `thinking.type = disabled` (`1` fast LLM call).
4. **HARD (`COMPLEX_LEGAL`):** LangGraph multi-violation / conditional synthesis via `deepseek/deepseek-flash` with `thinking.type = enabled` (internal `reasoning_content` strictly stripped before SSE).
5. **Optional Jev Escalation (`adapters/llm/jev_classifier_adapter.py`):** Local conformal classifier handles high-confidence queries with zero network hops; when `JEV_ESCALATION_ONLY=true` and `TYPESAFE_API_KEY` is configured, only uncertain boundary queries escalate to Jev with automatic fallback to local classification on timeout.

---

## 4. Frontend vs Legacy Web Responsibilities

- **`frontend/` (Primary Production UI):** Next.js 16 App Router + React 19 BFF. Proxies `/api/query/stream` as a raw `ReadableStream` (preserving split multi-byte Vietnamese UTF-8 frames), enforces Google OAuth2 Bearer + `Idempotency-Key` on `/api/chat/*`, provides Light/Dark tokens, accessible modal dialogs, Stop Generation (`AbortController`), and expandable legal citations.
- **`web/` (Minimal Embedded Static Fallback):** Lightweight single-page HTML/JS client served only when FastAPI runs standalone without Next.js.

---

## 5. Security Boundaries

- **Per-User BOLA/IDOR Enforcement:** Every chat session/message query scopes SQL predicates by `(id, user_id)`.
- **Untrusted Input Handling:** `16 KiB` body cap, Pydantic `extra="forbid"`, prompt-injection neutralization on user queries and retrieved OCR text, optional HMAC-SHA256 `CursorCodec` signing, and `trusted_proxy_hops` IP resolution.
- **Internal Route Isolation:** `/encode`, `/retrieve`, `/run` are never mounted in public `unified` mode unless `EXPOSE_INTERNAL_IN_UNIFIED=true` is explicitly enabled.
