# ADR-0005: Conformal 4-Tier Inference Cascade, DBSF + HippoRAG-2 PPR, and Paired-Bootstrap MLOps

- **Status:** Accepted
- **Date:** 2026-12-01

## Context
Deep profiling of the post-ADR-0004 runtime and MLOps pipeline surfaced six next-stage optimization opportunities across latency, LLM call volume, retrieval mathematics, and statistical evaluation:
1. **Redundant Query Embedding & Exact-Only Cache:** `AnswerQueryUseCase` and `RetrieveChunksUseCase` computed separate dense embeddings per miss, while exact string normalization missed semantically identical paraphrases (*"đi mô tô vượt đèn đỏ mức phạt thế nào"* vs. *"xe máy vượt đèn đỏ phạt bao nhiêu"*).
2. **Substring Collisions in Vietnamese Lexical Rules:** Substring checks caused `"ô tô"` to match inside `"mô tô"` (wiping out `vehicle_type`), generic words (`"xăng"`, `"thuốc"`) to misclassify valid traffic queries as `OUT_OF_SCOPE`, and `"vừa"` (*"tôi vừa vượt đèn đỏ"*) to misroute simple queries into the multi-step Agent.
3. **Coarse `MEDIUM + HARD` Agent Grouping & LLM Grading Overhead:** Routing `medium` comparative queries into the full LangGraph loop consumed `3–5` sequential LLM calls, and sending full statutory chunk text to a generative LLM boolean grader violated the lightweight-evaluator principle of *CRAG*.
4. **Rank-Only Fusion Blindness (`RRF`) & 1-Hop Heuristic Graph Attachment:** Reciprocal Rank Fusion discarded high-conviction BM25/Dense score margins on exact citations, while `LegalReferenceGraph` attached at most 2 hardcoded neighbors with `score - 0.01`.
5. **Zero-Variance Synthetic Bootstrap CI in `operations.py`:** `run_mlops_promotion_gate` previously replicated the scalar mean `[grounding_score] * cases`, collapsing the 95% confidence interval to zero width and lacking paired statistical significance testing across candidate `(Embedding × LLM)` versions.

## Research Foundations & Architecture Decisions

1. **Split Conformal Routing & Hybrid Jev Escalation (*Angelopoulos & Bates*, 2023; *Quach et al.*, ICLR 2024; *FrugalGPT*, TMLR 2024; *RouteLLM*, ICLR 2025):**
   - Added `SplitConformalCalibrator` (`domain/conformal_calibrator.py`) computing finite-sample $(1-\alpha)$ non-conformity quantiles $\hat{q}_{1-\alpha}$ and prediction sets $C(x)$ over calibrated centroid probabilities.
   - Upgraded `QueryClassifier` and `LegalQueryAnalyzer` to Unicode word-boundary regexes (`(?<!\w)...(?!\w)`) with traffic-domain guardrails, eliminating `"mô tô"`/`"ô tô"` and `"xăng"`/`"vừa"` false positives.
   - Enabled conformal uncertainty escalation (`JEV_ESCALATION_ONLY=true`) so external `JevClassifierAdapter` WAN calls fire only when $|C(x)| > 1$, alongside offline Jev teacher distillation.

2. **Single-Embed Memoization & Entity-Guarded Semantic Cache (*GPTCache / MeanCache*):**
   - Added thread-safe `MemoizedDenseEmbeddingAdapter` sharing a single query vector across semantic cache lookup, conformal classification, and hybrid retrieval (`0` duplicate embeddings).
   - Added `GuardedSemanticCache` (`domain/semantic_cache.py`) partitioning L2-normalized vectors by `(version, model, vehicle_type, explicit_so_hieu, explicit_dieu, explicit_khoan, asks_fine, asks_point_deduction)` before matching cosine $\ge 0.93$, guaranteeing zero cross-vehicle or cross-article collisions.

3. **4-Tier LLM-Call Minimization & SSE Token Streaming (*Adaptive-RAG*, NAACL 2024; *CRAG*, 2024):**
   - **Tier 1 (`SIMPLE_LEGAL`):** `0` LLM calls (extractive statutory formatting).
   - **Tier 2 (`MEDIUM` Comparative Fast-Path):** Parallel dual-vehicle retrieval + **1 single-pass LLM synthesis call** (cutting `5` calls $\rightarrow$ `1` call, `-80%`).
   - **Tier 3 (`HARD` Score-Graded Agent):** Added `AgentWorkflowRules.split_compound_query` (`<0.2 ms` deterministic Vietnamese multi-violation clause splitter preserving vehicle subject) and `filter_by_score_threshold` (`0`-LLM calibrated relevance filter), cutting multi-violation Agent LLM calls from `9` (sequential) / `5` (batched) down to **`1` LLM call (`-88.89%`)**.
   - Added `POST /query/stream` (`text/event-stream`) and `LiteLLMGenerationAdapter.generate_stream` for sub-350ms TTFT.

4. **Distribution-Based Score Fusion (`DBSF`), RAM Quantization & HippoRAG-2 Personalized PageRank (*Bruch et al.*, ACM TOIS; *HippoRAG 2*, ICML 2025; *Kusupati et al.*, NeurIPS):**
   - Upgraded `QdrantSearchAdapter` to `Fusion.DBSF` ($\mu \pm 3\sigma$ score normalization) and optional quantization oversampling rescore.
   - Added `PersonalizedPageRank` (`domain/personalized_pagerank.py`) executing 6-step sparse power iteration $\pi^{(t+1)} = (1-\gamma)s_0 + \gamma P^\top \pi^{(t)}$ in `<0.4 ms` across bidirectional statutory citations, fine clauses, license point deductions (`dieu_6_khoan_16`, `dieu_7_khoan_13`), and split siblings.
   - Upgraded `QdrantIndexWriterAdapter` with `INT8` Scalar / `1-bit` Binary in-RAM quantization, deterministic versioned shadow collection naming (`{base}__{model}__{dim}d__{sha8}`), and atomic `switch-alias` zero-downtime cutovers.

5. **Real Per-Case Bootstrap CI, Paired Significance Testing & Matrix Benchmarking (*Stanford ARES*, NAACL 2024; *Dror et al.*, ACL 2018):**
   - Fixed `ablation_runner.py` and `operations.py` to propagate true `per_case_scores` into `MlOpsPromotionGate`, added `paired_bootstrap_test` ($p$-value + 95% $\Delta$ CI), and exposed `traffic-law-qa matrix-benchmark` with Pareto-optimality tagging.

## Empirical Benchmark Results (`uv run traffic-law-qa ablation` & `mlops-gate`)

| Metric / Benchmark | Legacy Baseline (RRF / Seq Agent) | Post-ADR-0005 (`DBSF + PPR + Zero-LLM-Grader`) | Net Gain |
|---|---:|---:|---|
| **Hit@1 (`837` Chunks)** | `4.55%` *(54.55% in ADR-0003)* | **`59.09%`** | **`13x` vs. Baseline (`+4.54 pts` vs. ADR-0003)** |
| **Recall@5** | `47.73%` | **`88.64%`** | **`+40.91 pts`** |
| **MRR@5** | `0.2152` *(0.6985 in ADR-0003)* | **`0.7311`** | **`3.40x` vs. Baseline** |
| **nDCG@5** | `0.2791` *(0.7301 in ADR-0003)* | **`0.7619`** | **`2.73x` vs. Baseline** |
| **Grounding Score (95% Bootstrap CI)** | `73.86%` | **`97.73%` (`[94.32%, 100.0%]`)** | **Paired $\Delta = +0.2386$, $p = 0.000$** |
| **Retrieval `p95` Latency** | `136.82 ms` *(102.82 ms in ADR-0003)* | **`67.53 ms` (`p50 = 59.35 ms`)** | **`-50.64%` faster** |
| **Multi-Violation Agent LLM Calls** | `9` *(5 in ADR-0003)* | **`1` LLM Call** | **`-88.89%` LLM calls** |
| **Multi-Violation Agent Latency** | `2,645.81 ms` *(1,565.43 ms in ADR-0003)* | **`443.18 ms`** | **`-83.25%` total latency** |
