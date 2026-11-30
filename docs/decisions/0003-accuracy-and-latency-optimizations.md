# ADR-0003: Literature-Driven RAG Accuracy & Tail-Latency Optimization

- **Status:** Accepted
- **Date:** 2026-11-30

## Context
Profiling the 837-chunk Vietnamese Traffic Law corpus (`507` provisions from Laws `35/2024/QH15` and `36/2024/QH15`; `330` provisions from Decree `168/2024/NĐ-CP`) uncovered four concrete bottlenecks in vanilla Hybrid RRF RAG:
1. **Colloquial vs. Statutory Vocabulary Gap:** Everyday terms (*"vượt đèn đỏ"*, *"kẹp 3"*, *"bằng lái"*) diverge sharply from formal legal phrasing (*"không chấp hành hiệu lệnh của đèn tín hiệu giao thông"*, *"chở theo từ 03 người trở lên"*, *"giấy phép lái xe"*).
2. **Cross-Vehicle & Substring Provision Confusion:** Articles 6/13 (automobiles), Articles 7/14 (motorcycles), and Articles 8/16/19 (*"xe máy chuyên dùng"* — specialized machinery containing the substring *"xe máy"*) share ~90% identical violation wording, causing flat vector/BM25 search to mix fine brackets across vehicle classes.
3. **Decoupled Monetary Fines and License Point Deductions:** In Decree `168/2024/NĐ-CP`, `32.7%` of chunks carry cross-references (`referenced_dieu`), and license point deductions reside in terminal clauses (`dieu_6_khoan_16`, `dieu_7_khoan_13`) separated from monetary fine clauses.
4. **Sequential Multi-Hop Agent Overhead:** Serial retrieval, per-question LLM grading, and per-question LLM rewriting created `9+` sequential model round-trips on complex multi-violation queries.

## Research Foundations & Technical Decisions
1. **Snippet-Level IR Evaluation (`LegalBench-RAG`, Pipitone & Alami 2024):**
   - Replaced legacy Decree 100 labels with `24` verified Decree `168/2024/NĐ-CP` & Law `35, 36/2024/QH15` golden benchmark cases (`data/eval_test_cases.json`) and separated snippet-level IR metrics (`Hit@1`, `Recall@5`, `MRR@5`, `nDCG@5`) from end-to-end grounding scores.
2. **Contextual Query Expansion & Penalty-Aware Source Routing (`Anthropic Contextual Retrieval`, 2024):**
   - Added `LegalQueryAnalyzer` backed by externalized `configs/legal_lexicon.toml` to expand colloquial slang, parse explicit statutory citations (`Điều`, `Khoản`, `Số hiệu`), normalize Unicode-canonical cache keys, and route fine/point-deduction queries directly to `nghi_dinh` (eliminating double-fallback Qdrant queries and cutting retrieval `p95` by `45.5%`).
3. **Ratio-Normalized Structural Metadata Boosting:**
   - Added `StructuralBooster` separating `xe_may` (Articles 7, 14), `oto` (Articles 6, 13, 20, 21), and `xe_may_chuyen_dung` (Articles 8, 16, 19), plus explicit article/clause pinning and license-violation alignment (Article 18).
4. **Bidirectional Provision Reference Graph (`LegalGraphRAG` / Hierarchical Statutory RAG):**
   - Added pure-domain `LegalReferenceGraph` + O(1) `InMemoryCorpusLookupAdapter` linking primary fine clauses to terminal point-deduction clauses (`dieu_7_khoan_13`, `dieu_6_khoan_16`) and `_p1/_p2` split siblings without external graph-DB overhead.
5. **Confidence-Gated Reranking, ONNX Dense Runtime & Parallel-Batched Agent (`CRAG`, 2024; `Adaptive-RAG`, NAACL 2024; `Speculative RAG`, ICLR 2025):**
   - Added `GatedRerankerAdapter` bypassing Cross-Encoder inference when top-1 margin exceeds `fast_exit_margin`.
   - Added `FastEmbedDenseAdapter` (`provider = "fastembed"`) supporting quantized ONNX CPU inference alongside PyTorch and LiteLLM cloud embeddings.
   - Upgraded `LangGraphAgentAdapter` with `ThreadPoolExecutor` parallel sub-question retrieval, single-pass batched JSON grading (`batch_grader.txt`), and single-pass batched JSON rewriting (`batch_rewriter.txt`).

## Empirical Ablation Results (Reproducible via `uv run traffic-law-qa ablation`)

Evaluated across all `837` corpus chunks in Qdrant (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` + `Qdrant/bm25` Hybrid RRF):

| Pipeline Stage | Hit@1 | Recall@5 | MRR@5 | nDCG@5 | Grounding Score | Retrieval p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **0. Baseline Hybrid RRF** | `4.55%` | `47.73%` | `0.2076` | `0.2731` | `73.86%` | `189.00` |
| **1. + Contextual Query Expansion & Penalty Routing** | `4.55%` | `68.18%` | `0.3447` | `0.4237` | `88.64%` | `102.93` |
| **2. + Ratio-Normalized Structural Booster** | **`54.55%`** | **`88.64%`** | **`0.6985`** | **`0.7301`** | **`95.45%`** | `108.77` |
| **3. + Bidirectional Reference Graph (Top-3 Point-Deduction Link)** | **`54.55%`** | **`88.64%`** | **`0.6985`** | **`0.7301`** | **`95.45%`** | **`102.82`** |

### Multi-Hop Complex Agent Latency & Cost Ablation (3 Sub-Questions, 1 CRAG Rewrite Cycle)
- **Legacy Sequential Agent:** `9` serial LLM calls, `2,582.3 ms` (at `250 ms` simulated provider RTT; `~5.4–7.2 s` at `600–800 ms` cloud LLM RTT).
- **Parallel Retrieval + Single-Pass Batched Agent:** `5` LLM calls (**`-44.44%` LLM calls**), `1,574.1 ms` (**`-39.04%` total latency**).
