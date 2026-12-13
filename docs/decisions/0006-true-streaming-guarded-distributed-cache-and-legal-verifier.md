# ADR-0006: True End-to-End Streaming, Multi-Tier Distributed Guarded Caching, and Deterministic Legal Entailment Verification

- **Status:** Accepted & Implemented
- **Date:** 2026-12-13
- **Deciders:** Principal AI / Distributed Systems / SRE / Security Engineering

## 1. Context and Problem Statement

A full execution-path audit and baseline benchmark of `traffic-law-qa` (`commit 859cfd1b`) uncovered five production-critical gaps despite strong retrieval quality (`88.64%` Recall@5):

1. **Simulated SSE Buffering (`TTFT / Total = 0.9999`):** `POST /query/stream` materialized `list(query_use_case.execute_stream(...))` in `query_router.py`, and `AnswerQueryUseCase.execute_stream` called synchronous `self.execute()`, buffering 100% of LLM decoding before emitting sliced 8-word chunks.
2. **Statutory Bracket Collisions in Semantic Cache (`83.33%` Hard-Negative False Hit Rate):** `GuardedSemanticCache` partitioned by `(vehicle_type, so_hieu, dieu, khoan, asks_fine, asks_points)` but omitted numerical statutory brackets (alcohol BAC tiers, speed excess brackets, engine displacement `<125cc` vs `>=125cc`, temporal effective year `pre-2025` vs `2025`, and accident aggravation).
3. **Silent Container Graph Degradation:** `.dockerignore` excluded `data/` and `Dockerfile` omitted the `.jsonl` statutory corpus, causing `LegalReferenceGraph` and `HippoRAG-2` Personalized PageRank to silently disable inside Docker/Cloud Run containers.
4. **Multi-Replica State Fragmentation & Connection Churn:** Process-local semantic cache and rate limits fragmented across Cloud Run replicas; `PostgresChatRepository` opened a new TCP/TLS connection per SQL query; concurrent identical cache misses triggered duplicate upstream LLM calls.
5. **Post-Generation Legal Grounding & Prompt Injection:** Synthesized answers lacked deterministic verification of cited articles/fine amounts against retrieved provisions, `<statutory_evidence>` boundary isolation, and `01/01/2025` effective-date notices when users asked about expired Decree `100/2019/NĐ-CP`.

## 2. Decision

While strictly preserving Hexagonal Architecture invariants (`0` third-party imports in `domain/`, `ports/`, `application/`; `<= 320` lines per module; single Composition Root), we adopt six modular architectural upgrades:

1. **True End-to-End Unbuffered Streaming (`v1` SSE Protocol):**
   - Extend `TextGenerationPort.generate_stream` and `LegalAgentPort.stream_complex_query` so decomposition, hybrid retrieval, and zero-LLM score grading resolve verified citations *before* synthesis begins, returning a live token iterator.
   - Stream deltas through a bounded `asyncio.Queue(maxsize=32)` in `query_router.py` with periodic `: heartbeat` frames, immediate upstream `stream.close()` on client disconnect/`AbortController`, and a zero-buffering Next.js `ReadableStream` proxy (`/api/query/stream`) paired with a multi-byte UTF-8-safe client frame parser (`sse-client.js`) and `requestAnimationFrame` UI batching.
2. **Statutory-Bracket-Guarded Two-Level Distributed Caching + Singleflight:**
   - Enrich `LegalQueryAnalyzer` (including ASCII diacritic-free Vietnamese fallback) with deterministic `bac_tier`, `speed_tier`, `engine_cc_tier`, `temporal_marker`, and `aggravating_flags`, embedding all five into `GuardedSemanticCache.build_partition_key`.
   - Deploy `TieredAnswerCacheAdapter` (process-local L1 LRU + Redis L2 with `±10%` TTL jitter), `DistributedGuardedSemanticCache` (L1 RAM + bounded Redis partition list), `RedisSlidingWindowRateLimiter` (atomic ZSET sliding window with local fallback), and `SingleflightCoalescer` to eliminate cache-stampede duplicate upstream LLM calls.
3. **Deterministic Hybrid Legal Verifier & Static-Prefix Prompt Ordering:**
   - Introduce pure-domain `LegalAnswerVerifier` placing static system instructions and citation guardrails at byte `0` (maximizing vLLM `PagedAttention`, SGLang `RadixAttention`, and cloud prefix KV-cache hit rates), wrapping untrusted provisions in `<statutory_evidence>` tags, checking cited `Điều`/`Số hiệu`/VND amounts against retrieved evidence, appending `01/01/2025` temporal notices on legacy Decree 100 queries, and refusing to cache unverified or interrupted streams.
4. **Bounded Resource Lifecycle & Admission Bulkhead:**
   - Replace per-query PostgreSQL dials with `BoundedPostgresPool`, share lifecycle-managed `ThreadPoolExecutor`s, enforce `Idempotency-Key` deduplication on `/chat/sessions/{id}/messages`, and apply bounded `asyncio.Semaphore` admission control (`503` + `Retry-After: 2`) in `SecurityTelemetryMiddleware`.
5. **Build-Time Container Corpus Verification & Cloud Run Direct VPC Egress:**
   - Package verified `.jsonl` corpus files in `Dockerfile`, execute `RUN traffic-law-qa dataops-audit` at image build time, probe corpus + Qdrant health in `GET /ready`, and configure Cloud Run Direct VPC Egress (`PRIVATE_RANGES_ONLY`) + explicit `max_instance_request_concurrency` in `infra/terraform/main.tf`.

## 3. Consequences

- **Positive:** TTFT drops from `99.99%` of total generation time to initial retrieval + prefill (`<17%` in deterministic 6-chunk decode probe); hard-negative semantic cache collisions drop from `83.33%` (`5/6`) to `0.00%` (`0/6`); concurrent stampede LLM calls drop by `95%` (`20 → 1` on 20-way burst); zero orphan stream generators on client cancellation; `100%` Hexagonal AST and strict `mypy` compliance preserved.
- **Trade-offs & Mitigations:** L1 per-replica cache (`l1_ttl_seconds = 300`) trades up to 5 minutes of local memory retention for sub-0.05ms hot hits, bounded by versioned cache namespaces (`cache_version:model_sha8:prompt_sha8`) that invalidate automatically whenever corpus, collection, model, or prompt changes.
