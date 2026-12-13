# Cloud Infrastructure, Self-Hosted GPU Architecture, Cost & Capacity Analysis

## 1. Deployment Topologies: Unified vs. Distributed

| Topology | Configuration | Internal Network Hops | Recommended Scale & Rationale |
|---|---|---:|---|
| **Profile 1: Unified Stateless Cloud Run (Recommended Default)** | `DEPLOYMENT_MODE=unified`, `EMBEDDING_PROVIDER=litellm` (or `fastembed`), Managed Qdrant + Memorystore Redis + Cloud SQL/Neon + Managed Gemini Flash/Flash-Lite | **`0` internal service hops** | **Best for `0 → 500 RPS`.** Eliminates `3` internal HTTP serialization/IAM hops (`gateway → embedder → retriever → agent`), keeps the `837`-node `LegalReferenceGraph` (`< 3 MB` RAM) hot in every replica, and scales horizontally in seconds with minimal operational overhead. |
| **Profile 2: Unified Cloud Run + Dedicated GPU Inference (`vLLM` / `SGLang`)** | `DEPLOYMENT_MODE=unified`, `LITELLM_API_BASE=http://gpu-inference.internal:8080/v1` (`configs/profiles/self-hosted-gpu.toml`) | **`1` private VPC hop to GPU engine** | **Best for sustained high-volume traffic (`> 2.5M` complex queries/month)** or strict data-residency requirements. Cloud Run handles auth, caching, `OOS`/`EASY` zero-LLM tiers (`60–75%` of traffic!), and hybrid Qdrant retrieval, forwarding only uncached `MEDIUM`/`HARD` prompts to the GPU cluster. |
| **Profile 3: Distributed 4-Service Microservices** | `DEPLOYMENT_MODE=distributed` (`gateway`, `embedder`, `retriever`, `agent`) | `2–3` internal HTTPS hops | **Use ONLY** when running heavy `local_torch` GPU/CPU embedders (`AITeamVN/Vietnamese_Embedding`) that must scale independently from lightweight I/O-bound gateway replicas. |

> **Why No Kubernetes (GKE) or Neo4j by Default:** With `837` statutory chunks, the entire `LegalReferenceGraph` (`313` cross-references) occupies `< 3 MB` RAM and executes 6-step sparse `PersonalizedPageRank` in `< 0.4 ms`. Replacing in-RAM CSR/dict adjacency with Neo4j would add `5–25 ms` network RTT plus `$65–$200+/month` operational cost for zero recall gain. Similarly, Cloud Run v2 with explicit `max_instance_request_concurrency = 40` and Direct VPC Egress avoids GKE control-plane and node-management overhead.

---

## 2. Qdrant Vector Store Sizing (`837` Statutory Chunks)

- **Raw Vector Footprint (`837 × 1024d × FP32`):** `837 × 4,096 B ≈ 3.43 MB` (+ BM25 sparse postings + JSON payload `≈ 6–9 MB` total in RAM).
- **Engineering Conclusion on Quantization / Sharding:**
  - At `837` provisions, exact or single-shard in-RAM HNSW search already completes in single-digit milliseconds; multi-node sharding adds cross-shard scatter-gather latency and should **not** be enabled.
  - `INT8` scalar quantization (`QDRANT_QUANTIZATION=int8`, `always_ram=True`, `rescore=True`) remains useful once multi-decree expansion grows the corpus past `50,000+` chunks (`4x` RAM savings with `<0.3%` Recall@5 delta).

---

## 3. Self-Hosted GPU VRAM Math (`Qwen2.5-14B-Instruct-AWQ` on `1x NVIDIA L4 24 GB`)

$$\text{VRAM}_{\text{total}} = \text{Weights} + \text{KV Cache} + \text{Activations / CUDA Graphs} + \text{Runtime Overhead} + \text{Draft Model}$$

For `Qwen/Qwen2.5-14B-Instruct-AWQ` (`48` layers, `8` KV heads, `head_dim = 128`, `4-bit` AWQ weights, `FP8` KV cache = `1 byte/element`):

1. **Model Weights (`INT4 AWQ`):** $\approx 8.2\text{ GB}$
2. **Per-Token KV Cache (`FP8`):** $2 \times 48 \times 8 \times 128 \times 1\text{ B} = 98,304\text{ B} \approx 96\text{ KiB/token}$ (vs. `192 KiB/token` in `FP16` — **`2x` concurrent context capacity**).
3. **Runtime + CUDA Graphs + Chunked Prefill Workspace:** $\approx 2.4\text{ GB}$
4. **Available KV Pool at `gpu_memory_utilization = 0.90` (`21.6 GB` budget):**
   $$21.6 - 8.2 - 2.4 = 11.0\text{ GB} \implies \approx 120,000\text{ KV tokens concurrently in flight}$$
   - With average prompt `1,800` tokens (of which `~450` static prefix tokens are shared via `RadixAttention` / Automatic Prefix Caching!) + `350` output tokens (`~1,700` unique tokens/request), **one L4 24 GB GPU comfortably serves `64` concurrent active sequences without OOM**.
5. **Speculative Decoding (`EAGLE-3` / N-gram) Trade-off Rule:**
   - Adds `~0.8–1.5 GB` draft weights + verification FLOPs.
   - **Beneficial at low concurrency (`1–16` active sequences):** cuts single-stream `TPOT` by `1.5x–2.2x`.
   - **Counterproductive at high concurrency (`>= 32` active sequences):** GPU becomes compute-bound during target verification, reducing total cluster goodput. Keep disabled above `16` concurrent active decodes.

---

## 4. Infrastructure Cost Estimation & Managed API vs. Self-Hosted GPU Break-Even

Assumptions reflecting realistic traffic cascade distribution (`45%` L1/L2/Semantic Cache + `10%` OOS + `25%` `EASY` zero-LLM extractive = **`80%` of requests make `0` LLM calls**; only **`20%`** invoke `1` LLM synthesis call averaging `1,800` input + `350` output tokens):

| Architecture Option | Base Monthly Infra (Cloud Run min=1, Redis 1GB, Postgres, Qdrant) | LLM Inference Cost | Total @ `100k` req/mo (`20k` LLM calls) | Total @ `1M` req/mo (`200k` LLM calls) | Total @ `5M` req/mo (`1M` LLM calls) |
|---|---|---|---:|---:|---:|
| **A. Managed LiteLLM (`Gemini 2.0 Flash-Lite` / `Flash` mix)** | `~$85/mo` *(Cloud Run 1 vCPU/1Gi warm `~$28`, Memorystore 1GB `~$36`, Neon/Cloud SQL `~$21`, Qdrant Free/Starter)* | `~$0.35–$0.60` per `1,000` LLM calls (`1.8k` in / `350` out) | **`~$95/mo`** | **`~$185/mo`** | **`~$585/mo`** |
| **B. Self-Hosted `1x L4 24GB` Spot/Committed GPU VM (`vLLM`/`SGLang`)** | `~$85/mo` + `1x g2-standard-8 (L4)` (`~$260/mo` Spot or `~$490/mo` 1-yr CUD + ops overhead) | `$0` marginal per token (up to `~15–25` LLM RPS saturation) | `~$345–$575/mo` | `~$345–$575/mo` | **`~$345–$575/mo`** |

### Break-Even Conclusion
- Because the **4-Tier Cascade + Guarded Semantic Cache + Singleflight** eliminates **`~80%`** of LLM calls upfront, **Managed API via LiteLLM (Option A)** is dramatically cheaper and operationally simpler below **`~3.5M–5M` total user requests/month** (`~700k–1M` uncached complex LLM generations/month).
- Switch to **Self-Hosted `vLLM`/`SGLang` on L4 GPU (Option B)** only when sustained uncached complex traffic exceeds **`~800k` LLM calls/month** or when strict on-premise air-gapped compliance mandates zero external API egress.

---

## 5. Capacity Planning & Load-Testing Protocol (`infra/loadtest/k6_streaming_load.js`)

- **Open-Loop Arrival-Rate Methodology:** Uses k6 `ramping-arrival-rate` (avoiding closed-loop Coordinated Omission) across `cache_hot`, `easy`, `diacriticless`, `out_of_scope`, `medium_stream`, and `hard_stream` tiers.
- **Hard Spending & Overload Safeguards:**
  1. GCP Billing Budget Alerts are **not** hard caps — hard protection is enforced by `max_instance_count = 10` in Terraform, `MAX_CONCURRENT_REQUESTS = 64` admission bulkhead (`503` + `Retry-After: 2`), and distributed Redis sliding-window rate limits (`30 req/min/IP` on `/query`, `20 req/min/user` on `/chat`).
  2. In `k6_streaming_load.js`, `abortOnFail: true` aborts the load test automatically within `15s` if `http_req_failed >= 5%`, preventing runaway provider token spend during staging stress tests.
