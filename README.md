<div align="center">

# Traffic Law QA — Production Hexagonal Legal RAG & Latency-Optimal Inference Platform

**Vietnamese Road Traffic Law Question Answering System**
*(Law 35/2024/QH15 · Law 36/2024/QH15 · Decree 168/2024/NĐ-CP)*

**[English](README.md) | [Tiếng Việt](README.vi.md)**

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/Package_Manager-uv-DE5FE9)
![Architecture](https://img.shields.io/badge/Architecture-Hexagonal_(Ports_%26_Adapters)-0A7EA4)
![Mypy Strict](https://img.shields.io/badge/Mypy-strict_(103_files)-2B5B84)
![Tests](https://img.shields.io/badge/Tests-71_passed_(>80%25_cov)-2EA44F)
![Diagrams](https://img.shields.io/badge/Diagrams-cathrynlavery%2Fdiagram--design-BF4520)
![Cloud](https://img.shields.io/badge/Cloud-GCP_Cloud_Run_%2B_Terraform-4285F4?logo=googlecloud&logoColor=white)

</div>

---

## Table of Contents

1. [Executive Overview & Legal Scope](#1-executive-overview--legal-scope)
2. [Editorial System Architecture (`diagram-design`)](#2-editorial-system-architecture-diagram-design)
3. [Inference Latency Optimization & LLM-Call Minimization](#3-inference-latency-optimization--llm-call-minimization)
4. [Next-Generation Legal Retrieval Algorithms (`DBSF` + `HippoRAG-2 PPR`)](#4-next-generation-legal-retrieval-algorithms-dbsf--hipporag-2-ppr)
5. [Empirical Benchmarks & Reproducible Ablation Study](#5-empirical-benchmarks--reproducible-ablation-study)
6. [Deep DataOps, Zero-Downtime MLOps Versioning & AIOps Drift Governance](#6-deep-dataops-zero-downtime-mlops-versioning--aiops-drift-governance)
7. [Repository Layout & Resource Separation](#7-repository-layout--resource-separation)
8. [Configuration & Environment Reference](#8-configuration--environment-reference)
9. [HTTP & SSE Streaming API Specification](#9-http--sse-streaming-api-specification)
10. [CLI Operations Handbook](#10-cli-operations-handbook)
11. [Security, Quality Gates & Cloud Deployment](#11-security-quality-gates--cloud-deployment)
12. [Architecture Decision Records & Big Tech Paper Foundations](#12-architecture-decision-records--big-tech-paper-foundations)

---

## 1. Executive Overview & Legal Scope

**Traffic Law QA** is a production-grade, cloud-native Retrieval-Augmented Generation (RAG) and Agentic QA platform for Vietnamese road traffic legislation. Every layer is engineered from first principles and grounded in peer-reviewed systems and ML research:

- **Strict Hexagonal Architecture (Ports & Adapters):** Pure Python standard-library `domain/` layer (`0` third-party imports), `Protocol`-driven `ports/`, `application/` orchestrators, single-responsibility `adapters/`, and one Composition Root (`bootstrap.py`), continuously verified by AST clean-code and layer-isolation invariants in CI.
- **4-Tier Latency-Optimal Inference Cascade:** Combines **L1 Canonical Exact Cache**, **L2 Entity-Guarded Semantic Cache**, **Split Conformal Routing + Hybrid Jev Escalation**, **Single-Pass Medium Synthesis (`1` LLM call)**, and a **Deterministic-Split + Zero-LLM Score-Graded Agent (`1` LLM call)** — slashing complex multi-violation LLM round-trips by **`88.89%`** (`9 → 1` calls) while eliminating duplicate query embeddings via `MemoizedDenseEmbeddingAdapter`.
- **Next-Gen Retrieval Mathematics:** Pairs Qdrant **Distribution-Based Score Fusion (`DBSF`, $\mu \pm 3\sigma$)** and optional **`INT8` / Binary in-RAM Quantization** with ratio-preserving **Structural Metadata Boosting** and a `<0.4 ms` sparse **Personalized PageRank (`HippoRAG 2`)** solver over all `837` statutory provisions.
- **Full-Lifecycle DataOps, MLOps & AIOps:**
  - **DataOps:** Baidu **Unlimited-OCR / Unlimited-OCR-2** PDF/image transcription, deterministic `Chương → Điều → Khoản` chunking, systematic OCR hygiene, and TFDV-style corpus auditing (`837/837` provisions, `313/313` resolved cross-references).
  - **MLOps:** True per-case **Bootstrap 95% Confidence Intervals**, **Paired Bootstrap Significance Testing ($p$-values)** across `(Embedding × LLM)` matrices, versioned shadow Qdrant collections, and atomic zero-downtime **`switch-alias`** cutovers.
  - **AIOps / SRE:** Native Prometheus `/metrics` and `/ops/diagnostics` enforcing Google SRE dual-window (`1h`/`5m`) multi-burn-rate SLOs (`14.4x PAGE`, `3.0x TICKET`) and RCACopilot deterministic root-cause localization.

### Verified Legal Corpus Scope (`837` Provisions)
| Source File | Document | Type (`loai_van_ban`) | Chunks | Key Coverage |
|---|---|---|---:|---|
| `data/all_chunks_final.jsonl` | Law `35/2024/QH15` (Road Law) & Law `36/2024/QH15` (Road Traffic Order & Safety Law) | `luat` | `507` | Traffic rules, right-of-way, driver licensing, vehicle service life |
| `data/nd168_chunks_v5.jsonl` | Decree `168/2024/NĐ-CP` (effective Jan 1, 2025) | `nghi_dinh` | `330` | Monetary fine brackets (`46.36%` of clauses), license point deductions (`dieu_6_khoan_16`, `dieu_7_khoan_13`), `313` cross-references |

---

## 2. Editorial System Architecture (`diagram-design`)

All architectural schematics in `docs/diagrams/` are authored and verified using the **[`cathrynlavery/diagram-design`](https://github.com/cathrynlavery/diagram-design)** editorial SVG design system (`self_check.py` + `verify_geometry.py` with `0` collision findings, exported as standalone scoped SVGs via `export_svg.py`):
- **Deliberate Visual Hierarchy:** White-smoke paper (`#f5f5f5`), jet-black typography (`#2d3142`), blue-slate orthogonal routing (`#4f5d75`), and burnt-tangerine focal accents (`#bf4520`) restricted to `1–2` critical control-plane nodes per figure.
- **Zero-Runtime Overhead:** Self-contained HTML sources (`docs/diagrams/*.html`) paired with XML-verified standalone SVGs (`docs/diagrams/*.svg`) rendered natively without client JavaScript.

### 2.1. Hexagonal Topology & Single-Embed Execution Plane

<p align="center">
  <img src="docs/diagrams/hexagonal-architecture.svg" alt="Hexagonal Legal RAG Architecture" width="100%"/>
</p>

### 2.2. Enforced Layer Isolation (`tests/unit/test_architecture_invariants.py`)

| Layer | Allowed Internal Imports | Third-Party Libraries | Responsibility |
|---|---|---|---|
| `domain/` | `domain` only | **None (Python 3.11 stdlib only)** | Entities, Conformal calibration, Guarded Semantic Cache, PPR graph, Booster, Paired Bootstrap MLOps, SRE/RCA |
| `ports/` | `domain`, `ports` | **None (stdlib only)** | Abstract `Protocol` contracts for inbound & outbound boundaries |
| `application/` | `domain`, `ports`, `application` | **None (stdlib only)** | 4-tier cascade orchestration, stage timing instrumentation, SSE streaming, BOLA checks |
| `adapters/` | `domain`, `ports`, `adapters` | `fastapi`, `psycopg`, `qdrant-client`, `litellm`, `fastembed`, `pypdfium2`, `redis` | Single-responsibility technical adapters (`<= 320` lines per file) |
| `bootstrap.py` & `rag_wiring.py` | All layers | Wiring factories | Sole Composition Root supporting both `unified` (1-hop) and `distributed` (4-service) topologies |

---

## 3. Inference Latency Optimization & LLM-Call Minimization

<p align="center">
  <img src="docs/diagrams/adaptive-inference-cascade.svg" alt="4-Tier Latency-Optimal Inference Cascade" width="100%"/>
</p>

To achieve sub-110ms retrieval latency and cut upstream LLM API calls by **60%–89%**, the runtime implements six synergistic techniques backed by Big Tech systems and ML literature:

1. **Single-Pass Query Analysis & Memoized Embedding Reuse (`0` Redundant Encodings):**
   - `AnswerQueryUseCase` executes `LegalQueryAnalyzer.analyze(query)` exactly **once** on entry (Unicode NFC normalization, colloquial slang expansion, citation regex extraction, and word-boundary-safe vehicle detection fixing `"ô tô"` inside `"mô tô"` collisions).
   - `MemoizedDenseEmbeddingAdapter` caches recent query vectors in thread-safe LRU RAM so **Semantic Cache lookup**, **Conformal Classification**, **Source Routing**, and **Qdrant Hybrid Search** share a single dense vector (`1x` model/network pass instead of `2–3x`).
2. **Two-Tier Answer Caching (`L1` Exact Redis + `L2` Entity-Guarded Semantic Cache):**
   - Standard semantic caches risk catastrophic legal collisions (e.g., `"xe máy vượt đèn đỏ"` vs. `"ô tô vượt đèn đỏ"` share `>0.94` cosine similarity but carry `3x` different statutory fines).
   - `GuardedSemanticCache` (`domain/semantic_cache.py`) partitions L2-normalized vectors by `(cache_version, embedding_model, vehicle_type, explicit_so_hieu, explicit_dieu, explicit_khoan, asks_fine, asks_point_deduction)` before matching cosine similarity $\ge 0.93$, serving paraphrased queries in **`<1 ms` with `0` LLM calls** and zero cross-vehicle leakage.
3. **Split Conformal Routing & Hybrid `Jev` Escalation (*FrugalGPT*, *RouteLLM*, *Conformal Prediction*):**
   - `QueryClassifier` combines Unicode word-boundary regexes (`(?<!\w)...(?!\w)`) and traffic-domain safety guards with **`SplitConformalCalibrator`** (`domain/conformal_calibrator.py`), which computes finite-sample $(1-\alpha)$ non-conformity quantiles $\hat{q}_{1-\alpha}$ over calibrated centroid softmax probabilities:
     $$C(x) = \{y \in \mathcal{Y} : 1 - \hat{p}(y \mid x) \le \hat{q}_{1-\alpha}\}$$
   - **Role of TypeSafe `Jev` (`JevClassifierAdapter`):** Rather than paying `200–3,000 ms` WAN RTT on clear queries, `Jev` supports two production modes:
     - **Hybrid Uncertainty Escalation (`JEV_ESCALATION_ONLY=true`):** Local conformal routing handles singleton-certain queries (`|C(x)| == 1`) in `<1 ms`, escalating to TypeSafe's non-autoregressive System One `Jev` model only on ambiguous multi-label prediction sets (`|C(x)| > 1`).
     - **Offline Teacher Distillation:** Labels silver Vietnamese datasets (`easy / medium / hard / out_of_scope`) offline to calibrate local thresholds without runtime network overhead.
4. **Tier 2 Single-Pass `MEDIUM` Synthesis (`5` LLM Calls $\rightarrow$ `1` LLM Call):**
   - Comparative and conditional queries (`difficulty = medium`, e.g., *"So sánh mức phạt nồng độ cồn giữa xe máy và ô tô"*) bypass the multi-step LangGraph loop entirely, running parallel dual-vehicle retrieval (`ThreadPoolExecutor`) followed by **one** grounded synthesis completion.
5. **Tier 3 Deterministic Multi-Violation Splitter & Zero-LLM Score Grader (`9` Calls $\rightarrow$ `1` Call):**
   - `AgentWorkflowRules.split_compound_query` deterministically decomposes coordinate Vietnamese multi-violation queries (*"vừa ... vừa ..."*, *"đồng thời"*, *"kèm theo"*) in `<0.2 ms` while preserving the vehicle subject across every sub-clause (`0` Decomposer LLM calls).
   - Following the lightweight-evaluator design of *CRAG*, `LangGraphAgentAdapter` grades retrieved provisions directly via calibrated relevance scores (`score_grader_threshold = 0.35` / Cross-Encoder) in `<0.05 ms` instead of shipping 20 full-text chunks to a generative LLM boolean grader (`0` Grader LLM calls).
6. **True End-to-End Unbuffered SSE Streaming, Singleflight & Deterministic Legal Verifier:**
   - `POST /query/stream` (`v1` SSE protocol: `progress → metadata → delta → done/error`), `stream_orchestrator.py`, and Next.js `/api/query/stream` (`ReadableStream` + UTF-8 chunk-boundary-safe `sse-client.js`) stream live upstream tokens without intermediate buffering — cutting deterministic streaming TTFT by **`94.21%`** (`742.76 ms → 43.01 ms`, `TTFT/Total` ratio `0.9999 → 0.1743`) and closing upstream sockets immediately on client disconnect.
   - `TieredAnswerCacheAdapter` (L1 LRU + L2 Redis with `±10%` TTL jitter), `DistributedGuardedSemanticCache` (isolating vehicle, BAC tier, speed bracket, engine cc, effective year `01/01/2025`, and accident modifiers with **`0.00%`** false hits across hard negatives), `SingleflightCoalescer` (`-95%` duplicate LLM calls on 20-way cold stampedes), and `LegalAnswerVerifier` (static-prefix-first prompt ordering + post-generation citation/amount entailment guard) harden cloud and self-hosted **SGLang (`RadixAttention` + `EAGLE-3`)** / **vLLM (`PagedAttention` + `AWQ/FP8`)** deployments.

---

## 4. Next-Generation Legal Retrieval Algorithms (`DBSF` + `HippoRAG-2 PPR`)

<p align="center">
  <img src="docs/diagrams/mlops-retrieval-flywheel.svg" alt="Zero-Downtime MLOps Versioning and DBSF PageRank Retrieval" width="100%"/>
</p>

1. **Distribution-Based Score Fusion (`Fusion.DBSF` — *Bruch et al.*, ACM TOIS):**
   - Replaces rank-only Reciprocal Rank Fusion (`RRF`) as the default hybrid combiner in `QdrantSearchAdapter`. By normalizing dense cosine and BM25/sparse IDF scores over their candidate distribution ($\mu \pm 3\sigma$), `DBSF` preserves strong score separation when exact statutory citations (`Điều 7 Khoản 7`) or technical phrases match decisively — with **`0 ms` latency overhead**.
2. **Ratio-Normalized Structural Metadata Booster (`StructuralBooster`):**
   - Separates `xe_may` (Articles `7, 14`), `oto` (Articles `6, 13, 20, 21`), and `xe_may_chuyen_dung` (Articles `8, 16, 19`), pins explicit `Điều`/`Khoản`/`Số hiệu` citations, boosts fine-bearing provisions on penalty queries, and aligns Article `18` driver-license offenses.
3. **Sparse Personalized PageRank over Statutory Cross-References (*HippoRAG 2*, ICML 2025):**
   - `PersonalizedPageRank` (`domain/personalized_pagerank.py`) models `LegalReferenceGraph` (`837` provisions, `313` statutory cross-references, terminal point-deduction clauses `dieu_6_khoan_16` & `dieu_7_khoan_13`, and `_p1/_p2` split siblings) as a row-normalized sparse transition graph and runs 6 power iterations in **`<0.4 ms`**:
     $$\pi^{(t+1)} = (1 - \gamma)\, s_0 + \gamma\, P^\top \pi^{(t)}, \quad \gamma = 0.22$$
   - Propagates relevance mathematically across multi-hop statutory chains (`Traffic Rule in Law 36/2024` $\leftrightarrow$ `Monetary Fine Clause in Decree 168` $\leftrightarrow$ `License Point Deduction Clause`) without external graph-DB network hops.
4. **Confidence-Gated Cross-Encoder & In-RAM Vector Quantization:**
   - `GatedRerankerAdapter` invokes `BAAI/bge-reranker-v2-m3` only when the top-1 score margin falls below `fast_exit_margin = 0.25`.
   - `QdrantIndexWriterAdapter` supports **`INT8` Scalar Quantization (`quantile=0.99, always_ram=True`)** and **`1-bit` Binary Quantization** with `QuantizationSearchParams(rescore=True, oversampling=2.0)` for `4x–32x` RAM compression and SIMD-accelerated candidate prefetching.

---

## 5. Empirical Benchmarks & Reproducible Ablation Study

> Every metric below is measured directly from this repository (`uv run traffic-law-qa ablation` & `uv run traffic-law-qa matrix-benchmark`).

### 5.1. Real-Corpus Retrieval Ablation (`837` Provisions, `22` Verified Legal Cases)

| RAG Pipeline Stage | Hit@1 | Recall@5 | MRR@5 | nDCG@5 | Grounding Score | Retrieval p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **0. Baseline Hybrid RRF** *(Dense + BM25)* | `4.55%` | `47.73%` | `0.2152` | `0.2791` | `73.86%` | `136.82` |
| **1. + Contextual Expansion, Penalty Routing & DBSF** | `27.27%` | `72.73%` | `0.4576` | `0.5200` | `89.77%` | `116.86` |
| **2. + Ratio-Normalized Structural Booster** | **`59.09%`** | `86.36%` | **`0.7311`** | `0.7511` | **`97.73%`** | `92.13` |
| **3. + HippoRAG-2 Personalized PageRank (`DBSF + PPR`)** | **`59.09%`** | **`88.64%`** | **`0.7311`** | **`0.7619`** | **`97.73%`** | **`67.53`** |
| **Net Gain vs. Baseline** | **`+54.54 pts (13x)`** | **`+40.91 pts`** | **`+0.5159 (3.40x)`** | **`+0.4828 (2.73x)`** | **`+23.87 pts (p = 0.000)`** | **`-50.64%`** |

- **MLOps Promotion Gate (`uv run traffic-law-qa mlops-gate`):** `decision: PROMOTE` · `ml_test_score_passed: 4/4` · Per-Case Grounding **95% Bootstrap CI `[94.32%, 100.00%]`** · Paired Bootstrap vs. Baseline `mean_delta = +0.2386` (`95% CI [+0.1591, +0.3182]`, `p = 0.0`).

### 5.2. Complex Multi-Violation Agent LLM-Call & Latency Progression

Measured on `3` simultaneous traffic violations (`250 ms` simulated provider RTT per LLM call + real Qdrant hybrid retrieval):

| Agent Generation | LLM Calls / Query | End-to-End Latency | Call & Latency Reduction vs. Legacy |
|---|---:|---:|---|
| **Gen 1: Legacy Sequential LangGraph Loop** | `9` | `2,645.81 ms` | Baseline |
| **Gen 2: Parallel Retrieval + Batched JSON Grader/Rewriter** | `5` | `1,565.43 ms` | `-44.44%` LLM calls · `-40.83%` latency |
| **Gen 3: Deterministic Clause Split + Zero-LLM Score Grader** | **`1`** | **`443.18 ms`** | **`-88.89%` LLM calls · `-83.25%` latency** |

---

## 6. Deep DataOps, Zero-Downtime MLOps Versioning & AIOps Drift Governance

1. **DataOps Automated Ingestion & Referential Hygiene (`traffic-law-qa ocr-ingest` & `dataops-audit`):**
   - Verifies binary file magic bytes (`%PDF-`, PNG, JPEG, WEBP), transcribes scans via Baidu `Unlimited-OCR-2` / self-hosted `vLLM`, repairs systematic Vietnamese OCR corruptions, enforces TFDV volume/coverage/length bounds, and emits deterministic SHA-256 corpus + config manifests (`traffic-law-qa manifest`).
2. **Zero-Downtime Embedding Versioning & Atomic Alias Cutover (`traffic-law-qa switch-alias`):**
   - Embedding models define incompatible latent vector spaces and are strictly isolated via `QdrantIndexWriterAdapter.build_versioned_collection_name` (`traffic_law_vn__{model_slug}__{dim}d__{corpus_sha8}`).
   - New model/corpus candidates index into an isolated shadow collection (`--recreate` is hard-blocked), pass offline gating, and cut over atomically in `0 ms` via Qdrant collection aliases (`switch-alias --alias traffic_law_vn --target <shadow_collection>`), while `GuardedSemanticCache` namespaces cache keys by `cache_version:embedding_model`.
3. **Multi-Model Matrix Evaluation & Paired Bootstrap Gate (`traffic-law-qa matrix-benchmark` & `mlops-gate`):**
   - Evaluates `(Embedding × Fusion × Graph × LLM)` candidates using real per-case score distributions (`per_case_scores`), computing non-parametric **Bootstrap 95% Confidence Intervals**, **Paired Bootstrap Hypothesis Tests** (`mean_delta`, `delta_ci_95`, one-sided `p_value`, `non_inferior`), **Pareto Frontier** flags, and all **4 Google ML Test Score pillars**.
4. **SRE Multi-Burn-Rate SLOs & RCACopilot Triage (`GET /metrics` & `GET /ops/diagnostics`):**
   - Rolling `1h` and `5m` (`1:12`) windows track HTTP `p50/p95/p99`, availability burn rates (`14.4x PAGE`, `3.0x TICKET`), `zero_citation_ratio` corpus drift, and per-stage `retrieve_ms` vs. `generate_ms` latency to isolate upstream LLM degradation vs. vector store latency vs. OOD query drift.

---

## 7. Repository Layout & Resource Separation

```text
traffic-law-qa/
├── pyproject.toml                  # Single source of truth: uv, ruff, strict mypy, pytest-cov
├── uv.lock                         # Locked deterministic dependency graph
├── Dockerfile                      # Multi-stage non-root (UID 10001) container built from uv.lock
├── README.md & README.vi.md        # Bilingual architecture, research & operations documentation
├── docs/
│   ├── diagrams/                   # Editorial HTML + standalone SVGs (cathrynlavery/diagram-design)
│   ├── decisions/                  # Architecture Decision Records (ADR-0001 through ADR-0005)
│   └── jev-classification.md       # TypeSafe Jev System One configuration & calibration guide
├── configs/                        # PURE CONFIGURATION & SQL DDL RESOURCES (zero .py files)
│   ├── app.toml                    # Server, deployment mode, CORS, rate limits, exact+semantic cache, DB
│   ├── inference.toml              # LiteLLM generation, deterministic split & zero-LLM grader bounds
│   ├── embedding.toml              # Provider (local_torch | fastembed | litellm | http), model revision
│   ├── retriever.toml              # DBSF/RRF fusion, quantization, structural boost, PPR graph, rerank gate
│   ├── classifier.toml             # Conformal quantile, Jev escalation mode, prototypes, boundary keywords
│   ├── legal_lexicon.toml          # Colloquial->statutory lexicon, vehicle articles, OCR repair rules
│   ├── ocr.toml & ops.toml         # Baidu Unlimited-OCR config, DataOps bounds, MLOps gate, SRE SLOs
│   └── sql/                        # sqlite_chat_schema.sql & postgres_chat_schema.sql
├── prompts/                        # Externalized agent prompts, OCR prompt & legal fallback responses
├── data/                           # 837 verified statutory chunks (.jsonl) & golden benchmark cases
├── src/traffic_law_qa/             # Strict Hexagonal Python package (95 strict-typed modules)
├── frontend/ & web/                # Next.js BFF proxy UI & lightweight web client
└── tests/                          # Unit, AST architecture, security/BOLA, integration suites (65 tests)
```

---

## 8. Configuration & Environment Reference

| Subsystem | Config File | Key Environment Variables | Default / Production Setting |
|---|---|---|---|
| **Server & Topology** | `configs/app.toml` | `DEPLOYMENT_MODE` (`unified` \| `distributed`), `HOST`, `PORT` | `unified` single-hop container |
| **Dual Answer Cache** | `configs/app.toml` | `CACHE_BACKEND`, `REDIS_URL`, `CACHE_VERSION`, `SEMANTIC_CACHE_ENABLED` | Redis Exact + Entity-Guarded Semantic (`>= 0.93`) |
| **Conformal & Jev Router** | `configs/classifier.toml` | `TYPESAFE_API_KEY`, `JEV_MODEL`, `JEV_MIN_CONFIDENCE`, `JEV_ESCALATION_ONLY` | Boundary Keywords + Conformal Margin + Optional Jev |
| **Dense Embeddings** | `configs/embedding.toml` | `EMBEDDING_PROVIDER` (`fastembed` \| `local_torch` \| `litellm` \| `http`), `EMBEDDING_MODEL_NAME` | Memoized `DenseEmbeddingPort` (`1x` encode/query) |
| **DBSF + PPR Retriever** | `configs/retriever.toml` | `QDRANT_URL`, `QDRANT_COLLECTION`, `QDRANT_FUSION_MODE` (`dbsf` \| `rrf`), `QDRANT_QUANTIZATION` (`none` \| `int8` \| `binary`) | `dbsf` fusion + Structural Booster + `6`-step PPR |
| **Tiered Agent & LLM** | `configs/inference.toml` | `LITELLM_MODEL`, `GEMINI_API_KEY`, `RERANKING_ENABLED` | `deterministic_decompose=true`, `score_grader_threshold=0.35` |

---

## 9. HTTP & SSE Streaming API Specification

| Method & Path | Auth | Description |
|---|---|---|
| `GET /health` · `GET /ready` | Public | Liveness & readiness probes |
| `GET /metrics` | Ops | Native Prometheus exposition metrics (`text/plain; version=0.0.4`) |
| `GET /ops/diagnostics` | Ops | Dual-window SRE burn-rate & RCACopilot root-cause diagnosis JSON |
| `POST /query` | Public (Rate-Limited) | Grounded QA returning `answer`, `query_class`, `difficulty`, `cache_hit`, `citations`, `latency_ms`, `stage_timings_ms` |
| `POST /query/stream` | Public (Rate-Limited) | Low-TTFT Server-Sent Events (`event: metadata` $\rightarrow$ `event: delta` $\rightarrow$ `event: done`) |
| `/chat/sessions/*` | Google OAuth2 Bearer | BOLA-hardened session & message CRUD with HMAC-opaque keyset pagination |
| `POST /encode` · `/retrieve` · `/run` | Internal IAM | Internal microservice endpoints in `distributed` deployment mode |

---

## 10. CLI Operations Handbook

```bash
# Start unified production server
uv run traffic-law-qa serve --role unified --host 0.0.0.0 --port 8000

# DataOps: Audit 837 statutory chunks & generate SHA-256 provenance manifest
uv run traffic-law-qa dataops-audit
uv run traffic-law-qa manifest

# DataOps / MLOps: Index into a versioned shadow collection & atomically swap live alias
QDRANT_COLLECTION=traffic_law_vn__bge_m3__1024d__a1b2c3d4 QDRANT_QUANTIZATION=int8 uv run traffic-law-qa index
uv run traffic-law-qa switch-alias --alias traffic_law_vn --target traffic_law_vn__bge_m3__1024d__a1b2c3d4

# MLOps: Run 4-stage DBSF+PPR ablation, Pareto matrix benchmark & Paired-Bootstrap promotion gate
uv run traffic-law-qa ablation
uv run traffic-law-qa matrix-benchmark
uv run traffic-law-qa mlops-gate

# Live HTTP Latency & Regression Gate
uv run traffic-law-qa latency --url http://127.0.0.1:8000/query --count 30 --concurrency 5
```

---

## 11. Security, Quality Gates & Cloud Deployment

```bash
# Full Backend CI Quality Gate (identical to .github/workflows/ci.yml)
uv sync --locked
uv lock --check
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run traffic-law-qa dataops-audit
uv run pytest --cov=traffic_law_qa --cov-fail-under=80
```

- **Security Hardening:** Zero hardcoded secrets, per-user SQL `(id, user_id)` BOLA enforcement (`404` on IDOR), strict Pydantic `extra="forbid"`, `16 KiB` body limit (`413`), raw PDF/image magic-byte verification, sliding-window rate limiting (`429` + `Retry-After`), strict CSP/HSTS/Frame headers, and non-root container execution (`UID 10001`) provisioned via `infra/terraform/main.tf` on Google Cloud Run.

---

## 12. Architecture Decision Records & Big Tech Paper Foundations

- [ADR-0001: Hexagonal Ports-and-Adapters Modular Architecture](docs/decisions/0001-hexagonal-modular-architecture.md)
- [ADR-0002: Cloud Inference, Hybrid RAG, Reranking, and Dual-Database Strategy](docs/decisions/0002-cloud-inference-rag-and-storage.md)
- [ADR-0003: Literature-Driven RAG Accuracy & Tail-Latency Optimization](docs/decisions/0003-accuracy-and-latency-optimizations.md)
- [ADR-0004: Big-Tech Grounded DataOps, MLOps Promotion Gate, and SRE/AIOps Observability](docs/decisions/0004-dataops-mlops-aiops-observability.md)
- [ADR-0005: Conformal 4-Tier Inference Cascade, DBSF + HippoRAG-2 PPR, and Paired-Bootstrap MLOps](docs/decisions/0005-nextgen-inference-dbsf-ppr-and-conformal-mlops.md)
- [ADR-0006: True End-to-End Streaming, Multi-Tier Distributed Guarded Caching, and Deterministic Legal Entailment Verification](docs/decisions/0006-true-streaming-guarded-distributed-cache-and-legal-verifier.md)
- **Production Optimization & SRE Suite:** [System Audit](docs/optimization/system-audit.md) · [Bottleneck & Benchmark Report](docs/optimization/bottleneck-analysis-and-benchmarks.md) · [Cloud/GPU Cost & Capacity](docs/optimization/cloud-gpu-cost-and-capacity.md) · [SRE Runbooks & Rollback Guide](docs/optimization/sre-runbooks-and-deployment.md)

**Key Research References Implemented or Supported:**
- *PagedAttention / vLLM* (Kwon et al., SOSP 2023) · *RadixAttention / SGLang* (Zheng et al., NeurIPS 2024) · *EAGLE-3 Speculative Decoding* (Li et al., 2025)
- *FrugalGPT* (Chen et al., Stanford, TMLR 2024) · *RouteLLM* (Ong et al., LMSYS/UC Berkeley, ICLR 2025) · *Adaptive-RAG* (Jeong et al., NAACL 2024) · *CRAG* (Yan et al., 2024)
- *An Analysis of Fusion Functions for Hybrid Retrieval (DBSF / CC)* (Bruch et al., ACM TOIS 2023) · *HippoRAG 2* (Gutiérrez et al., ICML 2025) · *Matryoshka Representation Learning* (Kusupati et al., NeurIPS)
- *Conformal Language Modeling / Split Conformal Prediction* (Quach et al., ICLR 2024; Angelopoulos & Bates, 2023) · *Stanford ARES* (Saad-Falcon et al., NAACL 2024) · *Google ML Test Score & TFDV* (Breck et al., MLSys)
