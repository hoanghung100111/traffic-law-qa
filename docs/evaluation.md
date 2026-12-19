# Evaluation & Reproducible Benchmarks

> **Strict Measurement Honesty:** Every chart and table below is generated directly from checked-in JSON artifacts under `benchmarks/`. Retrieval metrics run on the **real `837`-chunk Vietnamese legal corpus**; streaming, concurrency, and singleflight sweeps run **locally against deterministic timed async mocks** and are never presented as live Cloud API RTT or physical GPU throughput.

---

## 1. Retrieval Quality (Real Corpus — `837` Chunks, `22` Golden Cases)

![Retrieval Ablation Chart](diagrams/chart-retrieval-ablation.svg)

| Configuration | Recall@5 | Grounding Score | Scope & Status |
|---|---:|---:|---|
| Baseline Dense-Only Retrieval | `47.73%` | `73.86%` | Real `837`-chunk corpus (`data/eval_test_cases.json`) |
| **DBSF + Structural Booster + In-Memory PPR** | **`88.64%`** (`+40.91 pts`) | **`97.73%`** (`+23.87 pts`) | **Real Corpus Validated** |

*Note: Retrieval `Recall@5` and `Grounding` measure evidence retrieval quality, not end-to-end LLM legal accuracy (which requires live API evaluation on an expanded 100–300 case golden set).*

---

## 2. Streaming TTFT, Singleflight & Independent Concurrency (Local Mock Benchmarks)

![Streaming & Concurrency Chart](diagrams/chart-streaming-and-stampede.svg)

| Benchmark Scenario | Environment & Artifact | Before / Control | After / Optimized | Key Takeaway |
|---|---|---:|---:|---|
| **SSE Streaming TTFT** *(240 ms 6-token decode)* | Local Win/Py3.11 · `baseline_metrics.json` vs `optimized_metrics.json` | `742.76 ms` (`ratio 0.9999`) | **`41.59 ms`** (`ratio 0.1707`) | **`-94.4%` TTFT** by eliminating full-response buffering |
| **Hard-Negative Semantic Cache** *(6 statutory bracket pairs)* | Local Win/Py3.11 · `baseline_metrics.json` vs `optimized_metrics.json` | `5 / 6` false hits (`83.33%`) | **`0 / 6`** (`0.00%`) | **`100%` false hits eliminated** via statutory-tier partition guards |
| **100 Identical Cold SSE Streams** *(210 ms mock + pre-flush verifier)* | Local Win/Py3.11 · `v3_managed_api_benchmark.json` | `100` LLM calls | **`1` LLM call** (`-99%`) · `302.11 streams/s` | Coalesces viral stampedes; `100/100` pre-flush verified |
| **100 Distinct Independent SSE Streams** *(separated honestly)* | Local Win/Py3.11 · `v3_managed_api_benchmark.json` | `100` LLM calls | **`100` LLM calls** · `302.06 streams/s` | `0` per-stream OS threads on single asyncio event loop |
| **600-Event Lossless Replay** *(exceeds `512` cap, `20` subs)* | Local Win/Py3.11 · `v3_managed_api_benchmark.json` | Risk of late-join truncation | **`all_byte_identical = true`** | Late joiners isolate cleanly; slow consumers get `slow_consumer_overflow` |

---

## 3. Managed LLM API Monthly FinOps Model (`100,000` Queries/mo, `30%` LLM Ratio)

![Monthly FinOps Cost Comparison](diagrams/chart-finops-monthly-cost.svg)

Assumptions: `30,000` LLM calls/month (`1,800` input tokens, `350` output tokens per call, excluding extra reasoning tokens, retries, embeddings, and cloud infrastructure). Computed deterministically from `src/traffic_law_qa/domain/model_registry.py` (`pricing_verified_date = 2026-12-13`, `benchmarks/v3_managed_api_benchmark.json`):

| Model Candidate | Provider / Model ID | Thinking | Uncached / Month | 25% Prefix Cache / Month | Role |
|---|---|---|---:|---:|---|
| **Qwen3.7 Flash** | `dashscope/qwen3.7-flash` | Yes | `\$2.99` | `\$2.78` | Budget candidate (adopt if real eval matches DeepSeek) |
| **Gemini 2.5/3.1 Flash-Lite** | `gemini/gemini-2.5-flash-lite` | No | `\$9.60` | `\$8.59` | Baseline comparison |
| **GPT-6 Luna** | `openai/gpt-6-luna` | No | `\$10.65` | `\$9.64` | Fast low-cost comparison |
| **Qwen3.8 Flash** | `dashscope/qwen3.8-flash` | Yes | `\$13.04` | `\$11.52` | Default isolated fallback |
| **DeepSeek V4.1 Flash (off-peak)** | `deepseek/deepseek-flash` | Yes | `\$14.40` | `\$12.88` | Default primary candidate (Adaptive Thinking) |
| **DeepSeek V4.1 Flash (peak)** | `deepseek/deepseek-flash` | Yes | `\$28.80` | `\$25.76` | Peak-hour upper bound |
| **GPT-6.1 Terra** | `openai/gpt-6.1-terra` | Yes | `\$106.50` | `\$96.38` | Hard-case escalation candidate |
| **Qwen4-Max** | `dashscope/qwen4-max` | Yes | `\$115.20` | `\$103.05` | Hard-case escalation candidate |

---

## 4. Reproducing Benchmarks & Charts

```bash
# 1. Run V3 local concurrency, lossless, and FinOps matrix benchmark
uv run python benchmarks/run_v3_managed_api_benchmark.py

# 2. Run V2 20/50/100 concurrency sweep
uv run python benchmarks/run_v2_streaming_benchmark.py

# 3. Regenerate all 8 architecture SVGs and 3 benchmark charts from JSON artifacts
uv run python scripts/generate_diagrams_and_charts.py
```

### Pending Real-World Evaluations (Blocked Locally by Credentials)
- Live `DEEPSEEK_API_KEY`, `DASHSCOPE_API_KEY`, `OPENAI_API_KEY`, and `GEMINI_API_KEY` quality & tail-latency comparison on an expanded 100–300 case Vietnamese legal golden set.
- Open-loop `k6` cloud saturation testing (`infra/loadtest/k6_streaming_load.js`) against live Google Cloud Run + Memorystore Redis.
