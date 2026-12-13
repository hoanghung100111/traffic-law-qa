# Production Optimization V2 — Capacity Planning, FinOps Cost Engineering & GPU Inference Matrix

> **Honesty & Scope Disclosure:** All local concurrency sweeps (`20 / 50 / 100` async SSE streams) were measured on Python `3.11.9` (Windows) with a deterministic `210 ms` (`6 tokens × 35 ms`) async LLM mock (`benchmarks/run_v2_streaming_benchmark.py`). Live cloud RTT, GCP Cloud Run autoscaling curves, and physical NVIDIA L4/A100 `vLLM`/`SGLang`/`EAGLE-3` benchmarks are **Configured** (not yet executed on live cloud/GPU hardware).

---

## 1. Per-Model Lifecycle & Endpoint Registry (`domain/model_registry.py`)

- **Retired Model Replaced:** `gemini/gemini-2.0-flash-lite` (shut down June 1, 2026) has been replaced across all defaults (`configs/inference.toml`, `configs/profiles/*.toml`, `infra/terraform/main.tf`, `.env.example`) by active GA models **`gemini/gemini-2.5-flash-lite`** and **`gemini/gemini-3.1-flash-lite`**.
- **Endpoint Isolation Fix:** `resolve_endpoint_spec()` guarantees managed cloud routes (`gemini/*`, `anthropic/*`, `vertex_ai/*`, `bedrock/*`) **never** inherit a self-hosted GPU `api_base`. In `configs/profiles/self-hosted-gpu.toml`, primary and medium routes both target `openai/Qwen/Qwen2.5-14B-Instruct-AWQ` served by `infra/gpu/vllm-serving.yaml` / `sglang-serving.yaml`, while `fallback_model = "gemini/gemini-2.5-flash-lite"` routes strictly to Google's managed endpoint (`api_base = None`).

---

## 2. Cloud Capacity Model (Little's Law & Database Connection Budget)

By Little's Law, required concurrency $L = \lambda \cdot W$ (arrival rate $\lambda$ in RPS $\times$ mean service time $W$ in seconds):

- **Mixed Traffic Service Time ($W$):** Assuming `45%` cache hits (`~15 ms`), `10%` OOS (`~10 ms`), `25%` `EASY` extractive (`~85 ms`), and `20%` `MEDIUM`/`HARD` streamed LLM (`~1.8 s` cloud duration):
  $$W_{\text{avg}} \approx 0.45(0.015) + 0.10(0.010) + 0.25(0.085) + 0.20(1.80) \approx 0.389\text{ s}$$
- **Per-Replica Sustainable RPS (I/O-bound Cloud Run `1 vCPU / 1 GiB`, `concurrency = 40`, native async SSE):**
  - Target `70%` concurrency headroom (`28` active slots): $\lambda_{\text{replica}} \approx 28 / 0.389 \approx 72\text{ RPS/replica}$ *(bound by upstream LLM RPM/TPM quota and Qdrant RTT rather than Python event-loop CPU once thread-per-request is removed)*.
- **Cluster PostgreSQL Connection Budget:**
  - `max_instance_count = 10` $\times$ `pool_max_size = 10` = **`100` max cluster DB connections** (fits safely inside Cloud SQL `db-f1-micro`/`db-custom-1-3840` or Neon PgBouncer pooler limits).

### Five Deployment Profiles

| Profile | Compute & Concurrency | Cache & DB | Inference Route | Target Workload | Status |
|---|---|---|---|---|---|
| **1. Local Dev** | Uvicorn local (`1` process) | Memory LRU + SQLite | `gemini/gemini-2.5-flash-lite` | Developer laptop & unit/integration CI | **Locally Validated** |
| **2. Economy Cloud** | Cloud Run `1 vCPU / 1 GiB`, `min=0, max=4, conc=40` | Memory LRU + Neon Free/Starter | `gemini/gemini-2.5-flash-lite` | `< 50k` req/mo, scale-to-zero (`~$15–$35/mo`) | **Configured** |
| **3. Production Cloud (Default)** | Cloud Run `1–2 vCPU / 1–2 GiB`, `min=1, max=10, conc=40` | Memorystore Redis 1 GB (Direct VPC) + Cloud SQL | `gemini-3.1-flash-lite` + `2.5-flash-lite` fallback | `100k–3M` req/mo (`~$95–$420/mo`) | **Configured** |
| **4. Self-Hosted GPU** | Cloud Run API + `1x L4 24 GB` VM (`vLLM`/`SGLang`) | Memorystore Redis + Cloud SQL | `Qwen2.5-14B-Instruct-AWQ` + Gemini fallback | `> 3.5M` req/mo or strict data residency | **Configured (GPU Unverified)** |
| **5. On-Premise Air-Gapped** | Docker Compose (`FastAPI` + `Qdrant` + `Redis` + `vLLM`) | Local Redis + PostgreSQL | `Qwen2.5-14B-Instruct-AWQ` (`fallback=""`) | Government / enterprise intranet | **Configured (Unverified)** |

---

## 3. GPU Inference Compatibility & Ablation Matrix (Configured — Pending Physical GPU)

| Technique | Engine / Flag | Expected Impact | Concurrency Sweet Spot | Risk / Trade-off | Status |
|---|---|---|---|---|---|
| **PagedAttention + Continuous Batching** | vLLM `--max-num-seqs=64` / SGLang `--max-running-requests=64` | Eliminates KV fragmentation; `2–4x` batch throughput | All levels (`1–64` seqs) | None | **Configured** |
| **Automatic Prefix Caching / RadixAttention** | vLLM `--enable-prefix-caching` / SGLang default | Reuses `~450`-token static system+guardrail prefix (byte `0`) across all requests | All levels | Minor KV pin overhead | **Configured + Prompt Aligned** |
| **Chunked Prefill + FlashAttention** | `--enable-chunked-prefill`, `VLLM_ATTENTION_BACKEND=FLASH_ATTN` | Prevents long legal prompts from stalling concurrent decodes | `>= 8` concurrent seqs | Requires Ampere/Ada/Hopper (`SM >= 80`, L4/A100) | **Configured** |
| **AWQ 4-bit Weights + FP8 KV Cache** | `--quantization=awq_marlin --kv-cache-dtype=fp8` | Fits 14B model + `~120k` KV tokens on `1x L4 24 GB` (`2x` KV capacity vs FP16) | `>= 16` concurrent seqs | Must pass Vietnamese numerical legal regression gate before promotion | **Configured** |
| **Speculative Decoding (`EAGLE-3` / N-gram)** | SGLang `--speculative-algorithm=EAGLE3` / vLLM `--speculative-model=[ngram]` | Cuts single-stream TPOT `1.5–2.2x` at low concurrency | **Low (`1–16` seqs) ONLY** | **Degrades goodput at `>= 32` seqs**; disabled by default until benchmarked | **Configured (Off by Default)** |

---

## 4. Measured V2 Concurrency Sweep (`benchmarks/v2_streaming_concurrency.json`)

> Measured locally on Python `3.11.9` (Windows) via `uv run python benchmarks/run_v2_streaming_benchmark.py` (`mocked_async_deterministic_210ms_decode`, commit `76334a9`).

| Concurrency | Streaming Singleflight | Upstream LLM Calls | Duplicate Reduction | Extra OS Threads | TTFT P50 / P95 | E2E P50 / P95 | Throughput (streams/s) | Est. Batch Cost |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `20` | `False` | `20` | `0.0%` | `16` | `41.89` / `73.39 ms` | `262.35` / `309.03 ms` | `63.95` | `\$0.00640` |
| `20` | **`True`** | **`1`** | **`95.0%`** | **`1`** | `50.78` / **`52.09 ms`** | `285.80` / **`287.17 ms`** | **`69.53`** | **`\$0.00032`** |
| `50` | `False` | `50` | `0.0%` | `4` | `52.73` / `54.09 ms` | `308.59` / `313.40 ms` | `158.64` | `\$0.01600` |
| `50` | **`True`** | **`1`** | **`98.0%`** | **`1`** | **`44.19`** / **`45.83 ms`** | **`280.09`** / **`281.85 ms`** | **`176.73`** | **`\$0.00032`** |
| `100` | `False` | `100` | `0.0%` | `4` | `58.23` / `97.44 ms` | `258.45` / `329.17 ms` | `295.49` | `\$0.03200` |
| `100` | **`True`** | **`1`** | **`99.0%`** | **`1`** | `64.02` / **`68.12 ms`** | `315.12` / **`319.26 ms`** | **`311.23`** | **`\$0.00032`** |

---

## 5. V2 Technique Evaluation Table

| Technique | Bottleneck | Implementation | Before | After | Latency | Throughput | Cost | Accuracy | Trade-off | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| **Per-Model Registry & Endpoint Isolation** | Retired `gemini-2.0-flash-lite` (`404`) & GPU `api_base` leaked onto Gemini fallback | `domain/model_registry.py`, `litellm_generation_adapter.py`, `configs/profiles/*.toml` | Retired model; fallback hit dead GPU URL | Active `2.5`/`3.1-flash-lite`; managed fallback `api_base=None` | Eliminates broken fallback timeouts | Preserves availability on GPU outage | Explicit USD/1M token tracking | Zero regression | Requires updating registry on future provider retirements | **Implemented & Locally Validated** |
| **Native Async SSE Streaming (`acompletion`)** | `query_router.py` spawned `1` OS thread per active SSE request | `application/async_stream_orchestrator.py`, `litellm_generation_adapter.py`, `query_router.py` | `1` OS thread per stream (`100` streams = `100` threads) | **`0` per-stream HTTP threads** (`1` retrieval offload thread total) | `44–68 ms` P95 TTFT across `20–100` streams | `311.23 streams/s` @ `100` concurrent (mock) | Lower RAM/CPU per Cloud Run replica | Identical verified output | Sync retrieval offloaded via bounded `asyncio.to_thread` | **Experimentally Validated (Local)** |
| **In-Process Async Streaming Singleflight** | Cold-miss bursts on `/query/stream` triggered `N` duplicate LLM calls | `application/streaming_singleflight.py`, `application/answer_query.py` | `20/50/100` streams -> `20/50/100` LLM calls | **`20/50/100` streams -> `1` LLM call (`-95%/-98%/-99%`)** | P95 TTFT **`-30.1%`** @ 100 conc (`97.44 -> 68.12 ms`) | **`+5.3%` to `+11.4%`** stream throughput | **`-95%` to `-99%`** LLM spend on cold stampedes | Zero cross-user leakage (`use_cache=False` bypasses) | In-process only; cross-replica coalescing requires Redis Pub/Sub if scale-out stampedes occur | **Experimentally Validated (Local)** |
| **FinOps Token Budget Tracker** | No rolling TPM admission cap protecting provider quotas | `domain/token_budget.py` (`TokenBudgetTracker`) | Unbounded token burst | Enforces per-request (`4,096`) & rolling TPM (`250k`) ceiling | Fast rejection before provider `429` | Protects steady-state goodput | Prevents runaway token spend | No impact | Local per-replica TPM; pair with distributed Redis rate limiter | **Implemented & Locally Validated** |
