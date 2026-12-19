# Operations, DataOps/MLOps & SRE Runbooks

![DataOps, MLOps & Reliability](diagrams/08-dataops-mlops-reliability.svg)

---

## 1. Zero-Downtime Corpus & Model Promotion Pipeline

1. **DataOps Audit (`uv run traffic-law-qa dataops-audit`):** Validates all `837` chunks (`507` law + `330` decree), verifies `313` directed cross-references have `0` unresolved links, and checks length anomalies.
2. **Shadow Indexing:** Index into a versioned Qdrant shadow collection (`traffic_law_vn__<corpus_sha>_<embed_ver>`).
3. **MLOps Promotion Gate (`uv run traffic-law-qa mlops-gate`):** Evaluates retrieval recall, grounding, and hard-negative semantic cache false-hit rate (`0%` required) before allowing promotion.
4. **Atomic Alias Switch (`uv run traffic-law-qa switch-alias`):** Swaps live Qdrant alias atomically; cache keys automatically roll over via corpus SHA-256 namespace (`compute_corpus_digest`), preventing stale cross-version cache hits.

---

## 2. Observability & SLOs

- **Prometheus `/metrics`:** Exposes request rate, error rate, active SSE streams, stream cancellations, cache hit/miss counters, user quality feedback (`traffic_law_qa_feedback_total{rating="up"|"down"}` via `POST /feedback`), and stage latency histograms (`cache_ms`, `classify_ms`, `retrieve_ms`, `generate_ms`, `ttft_ms`, `tpot_ms`). Avoids high-cardinality labels (`user_id`, raw query text). In `APP_ENV=production`, `/metrics` and `/ops/diagnostics` fail closed (`401`) unless `OPS_AUTH_TOKEN` is configured, and `/docs`/`/openapi.json` are disabled.
- **Opt-in Langfuse Tracing:** Set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` (and optional `LANGFUSE_HOST`) to emit PII-redacted per-request RAG traces via `LangfuseObserverAdapter` (graceful no-op when unset).
- **Readiness (`GET /ready`) vs Liveness (`GET /health`):** `/ready` verifies bundled corpus availability and Qdrant reachability; `/health` confirms process liveness.
- **Correlation IDs & Chunked Limits:** `SecurityTelemetryMiddleware` propagates `X-Request-ID`, enforces `16 KiB` body limits across both `Content-Length` and `Transfer-Encoding: chunked` requests, and scrubs Vietnamese PII (CCCD, phone, license plate, email) before outbound LLM prompts.

---

## 3. Incident Runbooks & Rollback

| Incident | Detection Signal | Automated Safeguard | Operator Action / Rollback |
|---|---|---|---|
| **LLM Provider `429` / `503` Outage** | Spike in `upstream_stream_interrupted` or circuit breaker open | `CircuitBreaker` fails over to isolated `fallback_model` (`dashscope/qwen3.8-flash`, `api_base=None`) or deterministic extractive fallback | Switch `LITELLM_MODEL` env var in Cloud Run revision; tighten `TokenBudgetTracker` TPM |
| **Redis Unavailable** | Redis connection timeout in `TieredAnswerCacheAdapter` | Graceful bypass to L1 in-memory LRU cache (never blocks legal answers) | Inspect VPC Direct Egress & Memorystore health; verify distributed rate limit fallback |
| **Qdrant Latency / Outage** | `/ready` degraded or retrieval timeout | Serves valid exact cache hits; returns explicit unavailable notice on cache misses (never fabricates law) | Fail over Qdrant alias or rollback to previous healthy collection snapshot |
| **Hallucinated Fine / Legal Regression** | `unverified_legal_claim_blocked` counter rises or golden eval fails | Pre-flush `LegalAnswerVerifier` blocks unverified statutory claims before SSE emission | Roll back Cloud Run traffic to prior revision (`gcloud run services update-traffic`); keep `semantic_enabled = false` |
| **Slow SSE Consumer / Client Disconnect** | `slow_consumer_overflow` or stream cancel rate rises | Bounded queue isolates & terminates slow subscriber; `aclose()` cancels upstream when `0` subscribers remain | Verify proxy buffering headers (`X-Accel-Buffering: no`) and `heartbeat_seconds` |
