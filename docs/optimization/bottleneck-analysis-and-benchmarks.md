# Bottleneck Analysis, Reproducible Benchmarks & Trade-off Report

## 1. Bottleneck Profiling Summary

Using monotonic `time.perf_counter()` stage instrumentation across the critical path (`Cache → Analyze → Classify → Embed → Qdrant DBSF → Structural Boost → Selective PPR → LLM Stream → Legal Verifier`), we isolated the dominant bottlenecks:

1. **LLM Decode Serialization & Double Buffering (Dominant TTFT Bottleneck — P0):**
   - `query_router.py:73` called `list(query_use_case.execute_stream(...))` and `AnswerQueryUseCase.execute_stream` called `self.execute(...)`, forcing `TTFT == Total E2E Latency` (`ratio = 0.9999`).
2. **Semantic Cache Statutory Collisions (Dominant Legal Accuracy Bottleneck — P0):**
   - High cosine similarity (`>0.95`) between queries differing only in numerical thresholds (`0.2` vs `0.5 mg/L` BAC; `8` vs `25 km/h`; `<125cc` vs `>=125cc`; `2023 NĐ 100` vs `2025`; `gây tai nạn`) produced an `83.33%` (`5/6`) false-hit rate on hard negatives.
3. **Cold-Miss Stampedes & Per-Query DB/Thread Churn (Dominant Concurrency Bottleneck — P1):**
   - Concurrent cache misses on hot legal news topics triggered `N` identical LLM + Qdrant round-trips; `PostgresChatRepository` performed a fresh TCP/TLS handshake per SQL query; `ThreadPoolExecutor` was instantiated and torn down per request.
4. **Silent Container Corpus Absence (Dominant Production Deployment Bottleneck — P0):**
   - `.dockerignore` excluded `data/`, causing clean containers to skip `LegalReferenceGraph` and `HippoRAG-2 PPR` expansion (`88.64% → 86.36%` Recall@5 drop and missing license point-deduction clauses).

---

## 2. Reproducible Baseline vs. Optimized Benchmark (`benchmarks/`)

- **Scripts:** `benchmarks/run_production_benchmark.py`, `src/traffic_law_qa/ablation_runner.py`, `infra/loadtest/k6_streaming_load.js`
- **Artifacts:** `benchmarks/baseline_metrics.json` (Before) vs. `benchmarks/optimized_metrics.json` (After)
- **Environment:** Python `3.11.9`, Windows `10.0.22631`, `837` verified statutory provisions (`507` statute + `330` Decree `168/2024/NĐ-CP`), deterministic `240 ms` (`6 tokens × 40 ms`) streamed LLM decode probe.

### 2.1. Core Performance, Streaming & Safety Comparison

| Metric | Baseline (`859cfd1b`) | Optimized (`feat/production-optimization`) | Measured Improvement | Validation Mode |
|---|---:|---:|---:|---|
| **Streaming First-Token Latency (`TTFT`)** *(240ms decode)* | `742.760 ms` | **`43.012 ms`** | **`-94.21%` (`17.3x` faster)** | Local Deterministic Provider |
| **Streaming `TTFT / Total` Buffering Ratio** | `0.9999` *(100% buffered)* | **`0.1743` *(True incremental)*** | **`-82.57%` buffering ratio** | Local + Next.js BFF Integration |
| **Inter-Token Latency (`ITL` / `TPOT`)** *(40ms source)* | Blocked until end | **`40.623 ms` / `40.543 ms`** | **`<0.7 ms` pipeline overhead/token** | Local Deterministic Provider |
| **Hard Multi-Violation HTTP E2E Latency** | `738.725 ms` | **`266.940 ms`** | **`-63.86%`** | FastAPI `TestClient` E2E |
| **Out-of-Scope Guard HTTP E2E Latency** | `52.665 ms` | **`16.077 ms`** | **`-69.47%`** | FastAPI `TestClient` E2E |
| **Diacritic-less Vietnamese (`vuot den do xe may...`)** | Cache miss (`false`) | **Semantic Cache Hit (`3.560 ms`)** | **Zero LLM + Zero Qdrant calls** | FastAPI `TestClient` E2E |
| **Hard-Negative Semantic Cache False-Hit Rate** | `83.33%` (`5 / 6` collisions) | **`0.00%` (`0 / 6` collisions)** | **`-83.33 pts` (100% eliminated)** | 6 Statutory Bracket Pairs |
| **20-Way Cold Cache-Miss Stampede LLM Calls** | `20` upstream calls | **`1` upstream call (`19` coalesced)** | **`-95.00%` duplicate LLM calls** | `ThreadPoolExecutor(20)` |
| **PostgreSQL TCP Handshakes (`5` sequential queries)** | `5` connections dialed | **`1` pooled connection reused** | **`-80.00%` connection dials** | `BoundedPostgresPool` Test |
| **Real-Corpus Retrieval (`DBSF + Booster + PPR`)** | `Recall@5 = 88.64%`, `p95 = 67.53 ms` | **`Recall@5 = 88.64%`, `Grounding = 97.73%`** | **Zero legal quality regression + container-guaranteed** | `837` Chunks Real Corpus |

---

## 3. Technique-by-Technique Summary & Trade-off Analysis

| Technique | Problem | Implementation | Evidence | Before | After | Improvement | Trade-off | Status |
|---|---|---|---|---|---|---|---|---|
| **True End-to-End SSE Streaming (`v1`)** | Backend & router buffered full answer before yielding fake deltas | `ports/llm_port.py`, `application/stream_orchestrator.py`, `adapters/http/query_router.py`, `frontend/app/api/query/stream/route.js`, `sse-client.js` | `benchmarks/optimized_metrics.json` + `streaming-proxy.test.mjs` | `TTFT = 742.76 ms` (`ratio 0.9999`) | `TTFT = 43.43 ms` (`ratio 0.1755`) | `-94.15%` TTFT | Dedicated daemon producer thread + 32-slot bounded queue per active stream | **Experimentally Validated** |
| **Upstream Cancellation on Disconnect** | Client Stop/disconnect left upstream LLM stream running and risked partial cache pollution | `stream_orchestrator.py` (`close_iterator_safely`), `litellm_generation_adapter.py` (`finally: stream.close()`), Next.js `AbortController` propagation | `test_true_streaming_low_ttft_cancellation_and_midstream_error_safety` | Full decode ran; no abort | Closed after `2/6` tokens; `0` partial cache writes | `-66.7%` wasted tokens in probe | Cloud providers may still bill in-flight prefill tokens already dispatched | **Experimentally Validated** |
| **Statutory-Bracket Semantic Cache Guard** | Cross-bracket BAC, speed, cc, year, and accident queries collided in semantic cache | `domain/legal_query_analyzer.py`, `domain/semantic_cache.py` (`bac_tier`, `speed_tier`, `engine_cc_tier`, `temporal_marker`, `aggravating_flags`) | `hard_negative_semantic_cache` benchmark | `5/6` false hits (`83.33%`) | `0/6` false hits (`0.00%`) | `100%` collision elimination | Slightly finer partition granularity reduces cross-bracket hits by design (required for legal safety) | **Experimentally Validated** |
| **L1 RAM + L2 Redis Cache + TTL Jitter + Singleflight** | Per-instance cache fragmentation, simultaneous TTL expiry storms, and cold-miss stampedes | `adapters/cache/tiered_cache_adapter.py`, `redis_cache_adapter.py`, `application/singleflight.py` | `singleflight_stampede_20_concurrent` | `20` LLM calls on 20-way burst | `1` LLM call (`19` coalesced) | `-95.0%` duplicate calls | Up to `l1_ttl_seconds` (`300s`) local memory footprint (`256` entries) | **Implemented & Locally Validated** |
| **Deterministic Legal Grounding & Temporal Verifier** | Potential hallucinated `Điều` / VND fine amounts, prompt injection, or unflagged expired `NĐ 100` answers | `domain/legal_answer_verifier.py` (`<statutory_evidence>` tags, article/amount entailment, `01/01/2025` temporal notice) | `test_legal_answer_verifier_*` | `0` post-generation checks | `100%` ungrounded articles/amounts flagged & blocked from cache | Eliminates fabricated citation caching | `<0.2 ms` regex verification CPU cost per synthesized response | **Implemented & Locally Validated** |
| **Static-Prefix-First Prompt & Adaptive Context Budget** | Dynamic query tokens early in prompt hurt KV prefix caching; excess chunks inflate prefill | `LegalAnswerVerifier.build_prefix_cached_prompt` & `build_budgeted_synthesis_context` (`max_context_tokens=2400`) | `domain/legal_answer_verifier.py` | Dynamic query preceded context | `100%` static system + guardrail prefix at byte `0` | Maximizes vLLM/SGLang/Cloud prefix cache hits | Caps total evidence characters to budget while keeping verbatim statutory text | **Implemented & Configured** |
| **Selective Graph Lookup vs. 6-Step PPR** | PPR ran 6 iterations even when `0` outgoing edges existed or explicit `Điều+Khoản` had direct neighbors | `application/retrieve_chunks.py` (`_expand_with_ppr`) | `retrieve_chunks.py:139-174` | Always ran 6 power iterations | Direct `O(1)` lookup on explicit citation; `0`-edge short-circuit | Eliminates redundant graph loops | None (`Recall@5 = 88.64%` preserved) | **Experimentally Validated** |
| **Bounded Postgres Pool & Shared ThreadPools** | Per-query TCP/TLS DB connect/close and per-query `ThreadPoolExecutor` creation | `adapters/persistence/postgres_pool.py`, `answer_query.py`, `langgraph_agent_adapter.py` | `test_distributed_cache_rate_limiter_fallback_pool_reuse_*` | `1` dial/query; `1` pool/query | `1` pooled connection; shared 4-worker pool | `-80%` DB dials in 5-query test | Holds up to `pool_max_size=10` idle DB sockets per replica | **Implemented & Locally Validated** |
| **Overload Admission Semaphore & Chat Idempotency** | Unbounded request queuing under spike; duplicate chat rows on network retry | `adapters/http/middleware.py` (`asyncio.Semaphore`), `application/manage_chat.py` (`Idempotency-Key`) | `test_ops_auth_internal_auth_admission_overload_*` | Unbounded queue; duplicate inserts | Fast `503` + `Retry-After: 2`; `1` persisted exchange on retry | Prevents OOM & duplicate chat history | Sheds excess burst above `MAX_CONCURRENT_REQUESTS` (`64`) cleanly | **Experimentally Validated** |
| **Docker Corpus Packaging & Cloud Run Direct VPC** | Missing `data/*.jsonl` broke container PPR; missing `vpc_access` broke Memorystore Redis | `Dockerfile`, `.dockerignore`, `infra/terraform/main.tf` | Build-time `dataops-audit` + Terraform config | PPR silently disabled in Docker; Redis unreachable | Build fails fast if corpus corrupt; `PRIVATE_RANGES_ONLY` VPC egress | Restores full `837`-provision graph in containers | Adds `~2.1 MB` JSONL corpus to container image | **Configured & Locally Verified** |
| **Self-Hosted GPU Profiles (`vLLM` / `SGLang`)** | No reproducible continuous-batching, AWQ+FP8 KV, or EAGLE-3 serving profiles | `infra/gpu/vllm-serving.yaml`, `infra/gpu/sglang-serving.yaml`, `configs/profiles/self-hosted-gpu.toml` | Manifests & VRAM budget math | Managed API only | Drop-in OpenAI-compatible `LITELLM_API_BASE` profiles | Enables fixed-cost high-volume serving | Operational overhead of GPU VM monitoring; speculative decoding disabled at high concurrency (`>=32`) | **Configured** *(Pending GPU hardware)* |

---

## 4. Boundaries & Items Not Yet Production-Validated (Honesty Disclosure)

In strict compliance with Engineering Principles 10 & 11, the following items are **Configured** with reproducible scripts/manifests but **NOT yet Production-Validated** in this local workstation session due to absence of live cloud credentials, paid GCP infrastructure, and physical NVIDIA L4/A100 GPUs:

1. **Live Cloud Provider WAN RTT & Billing Tail (`GEMINI_API_KEY` / `TYPESAFE_API_KEY`):** Local benchmarks use deterministic `240 ms` (`6 × 40 ms`) streamed provider mocks plus real `837`-chunk corpus data; real cloud TTFT (`~280–650 ms` on Gemini 2.0 Flash-Lite in `asia-southeast1`) must be measured in staging with `uv run traffic-law-qa latency` and `k6`.
2. **Self-Hosted GPU Throughput (`vLLM` / `SGLang` / `EAGLE-3`):** `infra/gpu/vllm-serving.yaml` and `sglang-serving.yaml` are configured for 24 GB L4 / A10G GPUs (`Qwen2.5-14B-Instruct-AWQ` + `FP8` KV cache), but empirical tokens/sec, EAGLE-3 acceptance rate, and `100–1,000` concurrent-user saturation curves require executing `infra/loadtest/k6_streaming_load.js` against a provisioned GPU staging host.
3. **GCP Terraform Apply (`Cloud Run` + `Memorystore Redis` Direct VPC Egress):** `infra/terraform/main.tf` is updated without running `terraform apply` (respecting the prohibition on creating paid cloud resources without explicit authorization).
