# Production Optimization V3 — Managed LLM API, Adaptive Thinking, Lossless & Verified Streaming

> **Honesty & Scope Disclosure:** All local concurrency sweeps (`100` identical vs `100` distinct SSE streams, `600`-event lossless replay, slow-consumer isolation, and pre-flush legal verification) were measured locally on Python `3.11.9` (Windows) with a deterministic `210 ms` async LLM mock (`benchmarks/run_v3_managed_api_benchmark.py`). Live `DEEPSEEK_API_KEY`, `DASHSCOPE_API_KEY`, `OPENAI_API_KEY`, and `GEMINI_API_KEY` quality/latency benchmarks and GCP Cloud Run staging tests are **Configured / Pending Live Credentials** — no mocked latency is claimed as real provider performance.

---

## 1. Managed LLM API Strategy & Adaptive Thinking

Because Traffic Law QA already offloads retrieval, citation grounding, and simple fine lookup to **DBSF Hybrid Search + Reference Graph PPR + Adaptive 4-Tier Routing**, the LLM is invoked on only **~30%** of traffic (`MEDIUM` and `HARD` queries). Self-hosting a dedicated GPU VM is therefore unnecessary below ~3.5M queries/month.

### Default Managed Routing (`configs/inference.toml` & `configs/profiles/managed-litellm.toml`)

| Tier | Route | Thinking Mode | Provider / Model | Purpose |
|---|---|---|---|---|
| **Cache Hit** | L1 LRU + L2 Redis Exact | None | No LLM call | Sub-20ms exact legal reuse |
| **OOS** | Deterministic refusal | None | No LLM call | Scope safety |
| **EASY** | Deterministic extractive | None | No LLM call | Exact `Điều`/`Khoản` + fine lookup |
| **MEDIUM** | Fast synthesis | `thinking.type = disabled` | `deepseek/deepseek-flash` | Low-TTFT comparative synthesis |
| **HARD** | Multi-violation / LangGraph | `thinking.type = enabled` | `deepseek/deepseek-flash` | Deep reasoning (internal `reasoning_content` stripped before SSE) |
| **Fallback** | Isolated cloud route (`api_base = None`) | Provider-safe | `dashscope/qwen3.8-flash` | Resilient multi-provider failover |

### Monthly FinOps Cost Comparison (`100,000` queries/mo · `30%` LLM ratio · `1,800` in / `350` out)

> Computed deterministically from `domain/model_registry.py` (`pricing_verified_date = 2026-12-13`, excluding extra reasoning tokens, retries, embeddings, and cloud infra):

| Model Candidate | Model ID | Thinking | Input / Output (\$/1M) | Monthly Cost (Uncached) | Monthly Cost (25% Prefix Cache) |
|---|---|---|---:|---:|---:|
| **Qwen3.7 Flash** *(budget candidate)* | `dashscope/qwen3.7-flash` | Yes | `\$0.03` / `\$0.13` | `\$2.99` | `\$2.78` |
| **Gemini 2.5/3.1 Flash-Lite** *(baseline)* | `gemini/gemini-2.5-flash-lite` | No | `\$0.10` / `\$0.40` | `\$9.60` | `\$8.59` |
| **GPT-6 Luna** | `openai/gpt-6-luna` | No | `\$0.10` / `\$0.50` | `\$10.65` | `\$9.64` |
| **Qwen3.8 Flash** *(default fallback)* | `dashscope/qwen3.8-flash` | Yes | `\$0.15` / `\$0.47` | `\$13.04` | `\$11.52` |
| **DeepSeek V4.1 Flash (off-peak)** *(primary)* | `deepseek/deepseek-flash` | Yes | `\$0.15` / `\$0.60` | `\$14.40` | `\$12.88` |
| **DeepSeek V4.1 Flash (peak)** *(primary)* | `deepseek/deepseek-flash` | Yes | `\$0.30` / `\$1.20` | `\$28.80` | `\$25.76` |
| **GPT-6.1 Terra** *(hard escalation)* | `openai/gpt-6.1-terra` | Yes | `\$1.00` / `\$5.00` | `\$106.50` | `\$96.38` |
| **Qwen4-Max** *(hard escalation)* | `dashscope/qwen4-max` | Yes | `\$1.20` / `\$4.80` | `\$115.20` | `\$103.05` |

---

## 2. Measured V3 Local Benchmark (`benchmarks/v3_managed_api_benchmark.json`)

Identical-key singleflight and distinct-key independent throughput are explicitly separated:

| Workload (`210 ms` async mock + pre-flush verifier) | Requests | Upstream LLM Calls | Verified | TTFT P50 / P95 | E2E P50 / P95 | Throughput |
|---|---:|---:|---:|---:|---:|---:|
| **100 Identical Streams** (`AsyncStreamingSingleflight`) | `100` | **`1`** (`-99%`) | `100/100` | `319.92` / `327.86 ms` | `319.92` / `327.87 ms` | `302.11 streams/s` |
| **100 Distinct Streams** *(independent queries)* | `100` | `100` | `100/100` | `319.82` / `324.14 ms` | `319.83` / `324.15 ms` | `302.06 streams/s` |
| **600-Event Lossless Replay** (`> 512` cap, `20` subs) | `20` | `1` | `all_byte_identical = true` | — | — | Zero gaps / zero drops |

> **Latency vs. Legal Correctness Trade-off:** On single-sentence statutory answers, pre-flush sentence-boundary verification holds the sentence until its terminator `.` before emitting, aligning `TTFT` with `Time to First Verified Answer` (`~320 ms` on a `210 ms` decode) while guaranteeing that **zero hallucinated fines or license points ever stream to the client**.

---

## 3. V3 Summary Evaluation Table

| Problem | Evidence | Root Cause | Solution | Changed Files | Benchmark Before | Benchmark After | Cost Impact | Quality Impact | Status |
|---|---|---|---|---|---|---|---|---|---|
| **Silent delta drops & late-join truncation in streaming singleflight** | `streaming_singleflight.py` dropped oldest queue items on `QueueFull` and capped `_history` at `512` | Bounded queue evicted deltas instead of isolating slow consumers; late joiners attached to truncated history | Monotonic `seq`, gap detection, isolated lossless fallback when replay truncated, explicit `slow_consumer_overflow` termination | `application/streaming_singleflight.py`, `tests/unit/test_v3_lossless_verified_and_usage.py` | Slow/late consumers risked missing legal tokens | `600`-event stream `100%` byte-identical; slow consumers cleanly terminated | Zero extra calls for healthy followers | Eliminates silent legal-text corruption | **Locally Validated** |
| **Post-stream legal verification leaked unverified fines** | `async_stream_orchestrator.py` ran `LegalAnswerVerifier` only after all deltas flushed | Tokens containing statutory numbers were emitted immediately | Sentence-boundary pre-flush `LegalAnswerVerifier` for statutory claims; extractive fallback or explicit block before emission | `application/async_stream_orchestrator.py` | Hallucinated fine could stream before cache skip | `99.000.000` hallucination blocked `100%` before first delta | No extra LLM calls | Enforces zero unverified fines/points streamed | **Locally Validated** |
| **Fake token accounting (`len(token_chunks)`)** | `async_stream_orchestrator.py` counted SSE frames as `output_tokens` | Provider `stream_options.include_usage` not requested or parsed | Pass `stream_options={"include_usage": True}`, parse `prompt`/`completion`/`reasoning`/`cached` tokens into `TokenUsage(source=...)` | `domain/model_registry.py`, `adapters/llm/litellm_generation_adapter.py`, `application/async_stream_orchestrator.py` | SSE delta count misreported as billing tokens | Real `provider_usage` parsed; explicitly `unavailable` when omitted | Accurate FinOps `Cost per Correct Answer` | Prevents billing/telemetry distortion | **Locally Validated** |
| **Static model config without Adaptive Thinking** | `configs/inference.toml` lacked `thinking.type` differentiation between MEDIUM & HARD | Single non-thinking config for all complexities | Default `deepseek/deepseek-flash` (`disabled` on MEDIUM, `enabled` on HARD with `reasoning_content` stripped), fallback `dashscope/qwen3.8-flash` | `configs/inference.toml`, `configs/profiles/managed-litellm.toml`, `rag_wiring.py`, `.env.example` | Uniform non-thinking route | Provider-safe `thinking.type` toggle + zero CoT leakage | `\$14.40–\$28.80/mo` @ 30k calls (`\$2.99` if Qwen3.7 wins real eval) | Higher HARD reasoning without MEDIUM TTFT tax | **Implemented / Pending Real API Eval** |
