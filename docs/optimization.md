# Systems Engineering & Optimization Guide

This guide documents **why** each optimization exists in Traffic Law QA, the exact mechanism implemented in `src/`, its measured impact, trade-offs, and current verification status.

![Latency Optimization Before vs After](diagrams/04-latency-optimization.svg)

---

## Master Summary Table

| Mindset | Optimization | Bottleneck Addressed | Implementation | Measured Impact | Status |
|---|---|---|---|---|---|
| **Compute Less** | 4-Tier Adaptive Routing + Adaptive Thinking | Calling heavy reasoning LLM on every simple/OOS query | `domain/query_classifier.py`, `rag_wiring.py`, `litellm_generation_adapter.py` | `~70%` traffic avoids LLM (cache/OOS/EASY); `thinking.type=disabled` on MEDIUM | **Implemented · Locally Tested** |
| **Compute Once** | L1/L2 Exact Cache + Lossless Streaming Singleflight | Repeated hot queries & cold-miss SSE stampedes | `adapters/cache/tiered_cache_adapter.py`, `application/streaming_singleflight.py` | `100` identical SSE streams → `1` LLM call (`-99%`); `0` dropped tokens on `600`-event stream | **Mock Benchmark · Locally Tested** |
| **Retrieve Precisely** | Hybrid Dense+BM25 + DBSF + Structural Boost + PPR | Vector-only search misses exact `Điều`/`Khoản` & cross-references | `domain/structural_booster.py`, `domain/legal_reference_graph.py`, `domain/personalized_pagerank.py` | `Recall@5`: `47.73% → 88.64%` (`+40.91 pts`); `Grounding`: `73.86% → 97.73%` | **Real Corpus Validated** (`837` chunks) |
| **Process Selectively** | Adaptive Top-K + Context Budgeting + Direct Sibling Lookup | Bloated input prompts increase prefill latency & dilute key clauses | `domain/legal_answer_verifier.py`, `application/retrieve_chunks.py` | Caps context to `2,400` tokens; deduplicates chunks; skips PPR when direct sibling suffices | **Implemented · Locally Tested** |
| **Process Concurrently** | Native `asyncio` SSE + `litellm.acompletion` + Bounded Pool | `1` OS thread per SSE stream exhausted threads under concurrency | `adapters/http/query_router.py`, `adapters/persistence/postgres_pool.py` | `0` per-stream HTTP threads (`302 streams/s` on `100` concurrent mock streams) | **Mock Benchmark · Locally Tested** |
| **Stream Early** | End-to-End Unbuffered SSE + Pre-Flush Legal Verifier | Full-answer buffering caused `742 ms` TTFT; post-stream verify risked wrong fines | `application/async_stream_orchestrator.py`, `frontend/app/api/query/stream/route.js` | TTFT `742.76 → 41.59 ms` (`-94.4%` unguarded) / `319.9 ms` pre-flush verified; `0` leaked fines | **Mock Benchmark · Locally Tested** |
| **Reuse Resources** | In-Memory Adjacency Graph + Prefix-Aligned Prompts | Running Neo4j for `837` chunks adds network hop & ops overhead | `domain/legal_reference_graph.py`, `domain/legal_answer_verifier.py` | Sub-ms graph lookup in RAM; static system prompt at byte `0` enables provider prefix cache | **Implemented · Locally Tested** |
| **Scale on Demand** | Stateless Cloud Run + Direct VPC Redis + Admission Semaphore | Unbounded queues cause OOM; local rate limits break on scale-out | `adapters/http/middleware.py`, `adapters/security/redis_rate_limiter.py`, `infra/terraform/main.tf` | Bounded concurrency (`64` ASGI slots, `40` Cloud Run conc), `100` max cluster DB conns | **Configured Only** (Cloud) |
| **Optimize Cost** | Managed API Registry + Real `TokenUsage` + Token Budget | Retired model `404`s; `len(deltas)` faked billing; overpaying for flagship models | `domain/model_registry.py`, `domain/token_budget.py` | `\$2.99–\$28.80/mo` @ `100k` queries (`30%` LLM) vs `\$106.50` flagship; exact `provider_usage` | **Implemented · Cost Model** |
| **Fail Safely** | Circuit Breaker + Endpoint-Isolated Fallback + Idempotency | Dead primary endpoint or retry storms duplicate chat messages | `domain/circuit_breaker.py`, `adapters/llm/litellm_generation_adapter.py` | Managed fallback strictly `api_base=None`; `Idempotency-Key` prevents duplicate writes | **Implemented · Locally Tested** |
| **Verify Critical Facts** | Pre-Flush Verifier + Statutory-Bracket Cache Guards + DataOps | Cosine similarity conflated BAC/speed/vehicle tiers (`83.3%` false hit) | `domain/semantic_cache.py`, `domain/legal_answer_verifier.py`, `domain/data_quality_auditor.py` | Hard-negative false cache hits: `5/6 → 0/6` (`0.0%`); `0` unresolved corpus refs | **Locally Tested** |

---

## Detailed Engineering Breakdown

### 1. Compute Less — Adaptive Inference Cascade & Thinking Mode
- **Problem → Root Cause:** Routing every legal query to a reasoning LLM wastes 60–75% of latency and API spend on out-of-scope chatter and direct fine lookups that are already structured in `Decree 168/2024/NĐ-CP`.
- **Decision & Mechanism:** Four-tier cascade (`OOS` → deterministic refusal; `EASY` → deterministic extractive formatter; `MEDIUM` → `deepseek/deepseek-flash` with `thinking.type = disabled`; `HARD` → `deepseek/deepseek-flash` with `thinking.type = enabled`, stripping internal `reasoning_content`).
- **Trade-off:** Requires maintaining high-precision query classification thresholds (`domain/conformal_calibrator.py`) so multi-condition queries are never misrouted to `EASY`.

### 2. Compute Once — Versioned Exact Cache & Lossless Streaming Singleflight
![Lossless Streaming Singleflight](diagrams/05-streaming-singleflight.svg)
- **Problem → Root Cause:** Under breaking news or viral traffic-law spikes, `N` concurrent cold SSE requests trigger `N` identical LLM calls. Earlier naive singleflight dropped deltas on slow queues and truncated late joiners after `512` events.
- **Decision & Mechanism:**
  - `TieredAnswerCacheAdapter` combines L1 process-local LRU + L2 Redis exact cache namespaced by corpus SHA-256 (`compute_corpus_digest`).
  - `AsyncStreamingSingleflight` stamps every event with a monotonic `seq`, detects gaps, isolates late subscribers onto a dedicated lossless stream if the `512`-event replay cap is exceeded, and terminates slow consumers with explicit `slow_consumer_overflow` instead of silently dropping legal tokens. Private sessions (`use_cache=False`) always bypass coalescing.
- **Evidence:** `100` identical cold streams execute **`1` LLM call (`-99%`)**; `600`-event replay across `20` subscribers is **`100%` byte-identical** (`benchmarks/v3_managed_api_benchmark.json`).
- **Trade-off:** In-process singleflight eliminates per-replica stampedes; cross-replica coalescing requires Redis Pub/Sub only if multi-instance cold bursts prove significant in cloud metrics.

### 3. Retrieve Precisely — Hybrid DBSF + Structural Boosting + In-Memory PPR
![Data Ingestion & Retrieval](diagrams/03-data-ingestion-and-retrieval.svg)
- **Problem → Root Cause:** Pure dense cosine similarity struggles with exact Vietnamese statutory identifiers (`Điều 7 Khoản 7 Điểm b`) and cross-referenced clauses.
- **Decision & Mechanism:** Combine `AITeamVN/Vietnamese_Embedding` dense vectors with BM25 sparse vectors fused via **DBSF (Distribution-Based Score Fusion)**, boost exact `loai_van_ban`/`dieu_so`/`khoan_so` metadata matches (`domain/structural_booster.py`), and expand multi-hop legal references via **Personalized PageRank** over an in-memory weighted adjacency list (`domain/legal_reference_graph.py`).
- **Why Not Neo4j?** The entire corpus is `837` chunks (`313` directed cross-references), consuming `< 2 MB` RAM with sub-millisecond traversal and zero network hop.
- **Evidence:** Real `837`-chunk corpus ablation improved `Recall@5` from **`47.73% → 88.64%`** and `Grounding` from **`73.86% → 97.73%`**.

### 4. Process Selectively — Context Budgeting & Direct Sibling Lookup
- **Problem → Root Cause:** Dumping 15 raw chunks into the synthesis prompt inflates input tokens, prefill latency, and distraction errors.
- **Decision & Mechanism:** `LegalAnswerVerifier.build_budgeted_synthesis_context()` deduplicates overlapping chunks, prioritizes primary penalty clauses, and enforces `max_context_tokens = 2400`. When a direct parent/sibling lookup satisfies the clause condition, multi-hop PPR expansion is skipped.

### 5. Process Concurrently — Native Async I/O & Bounded Connection Pooling
- **Problem → Root Cause:** The initial streaming endpoint spawned `1` OS thread per active SSE connection via a sync-to-async queue bridge; unbounded DB connections risk exhausting PostgreSQL under scale-out.
- **Decision & Mechanism:** Replaced thread-per-stream with native `asyncio` streaming (`litellm.acompletion(stream=True)` → `execute_stream_async` → FastAPI `StreamingResponse`), keeping `asyncio.to_thread` strictly for bounded synchronous retrieval. PostgreSQL uses `BoundedPostgresPool` (`max_size = 10/replica`).
- **Distinction:** Async I/O multiplexes hundreds of network-bound streams on `1` event loop without OS thread overhead, whereas parallel retrieval executes independent sub-question fetches concurrently.

### 6. Stream Early — Unbuffered End-to-End SSE & Pre-Flush Legal Verification
- **Problem → Root Cause:** Buffering the entire LLM answer before returning SSE caused `TTFT = 742.76 ms` (`99.99%` of total time). Conversely, streaming unverified tokens risks displaying a hallucinated fine before post-stream verification runs.
- **Decision & Mechanism:**
  - Next.js BFF (`/api/query/stream`) forwards raw `ReadableStream` chunks with `TextDecoder({ stream: true })` so split multi-byte Vietnamese UTF-8 characters never corrupt.
  - `async_stream_orchestrator.py` flushes non-statutory prose immediately, while holding sentences containing statutory markers (`đồng`, `triệu`, `điểm`, `Điều`, `Khoản`) until their sentence boundary and running `LegalAnswerVerifier` **before flushing**. Any hallucinated fine is blocked before emission and replaced by deterministic extractive fallback.
- **Trade-off:** On single-sentence statutory responses, TTFT aligns with `Time to First Verified Answer` (`~320 ms` on a `210 ms` mock decode) — explicitly prioritizing legal safety over raw unverified TTFT.

### 7. Optimize Cost — Managed API Registry, Real Token Accounting & FinOps
![Cost Optimization Layers](diagrams/07-cost-optimization.svg)
- **Problem → Root Cause:** Counting SSE frames (`len(token_chunks)`) distorted FinOps telemetry; calling a single flagship model for every query costs `$106.50/mo` even at moderate volume.
- **Decision & Mechanism:**
  - `LiteLLMGenerationAdapter` passes `stream_options={"include_usage": True}` and captures real `prompt_tokens`, `completion_tokens`, `reasoning_tokens`, and `cached_input_tokens` into `TokenUsage(source="provider_usage")`.
  - Static system instructions are placed at byte `0` (`build_prefix_cached_prompt`) to maximize provider prompt caching.
  - `TokenBudgetTracker` enforces per-request (`4,096`) and rolling TPM (`250k`) ceilings before upstream `429` throttling.
- **Why Managed API over Self-Hosted GPU?** At `100,000` queries/month (`30%` LLM ratio), Managed API (`DeepSeek V4.1 Flash` or `Qwen3.7/3.8 Flash`) costs **`\$2.78–\$28.80/mo`**, whereas a single `24/7` NVIDIA L4 VM costs `~\$550–\$700/mo`. Self-hosted GPU only breaks even above `~3.5M` queries/month or under strict air-gapped data residency.

### 8. Verify Critical Facts & Fail Safely
- **Semantic Cache Guards (`domain/semantic_cache.py`):** Disabled by default (`semantic_enabled = false`). Even when enabled, cache partitions strictly isolate `vehicle_type`, `bac_tier`, `speed_tier`, `engine_cc_tier`, `temporal_marker`, and `accident_aggravation`, cutting hard-negative false hits from **`5/6 (83.3%)` → `0/6 (0.0%)`**.
- **Endpoint-Isolated Circuit Breaker (`domain/circuit_breaker.py`):** Managed cloud fallbacks (`deepseek/*`, `dashscope/*`, `gemini/*`, `openai/gpt-*`) never inherit a self-hosted `api_base`.
