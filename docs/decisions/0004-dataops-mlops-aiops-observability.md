# ADR-0004: Big-Tech Grounded DataOps, MLOps Promotion Gate, and SRE/AIOps Observability

- **Status:** Accepted
- **Date:** 2026-11-30

## Context
Unlike deterministic CRUD APIs, legal RAG systems can fail silently: HTTP endpoints continue returning `200 OK` even when OCR artifacts corrupt statutory phrases, cross-references break during corpus updates, retrieval recall regresses after prompt/model changes, or out-of-distribution queries drive up zero-citation responses.

## Research Foundations & Architecture Decisions

1. **DataOps — Baidu Unlimited-OCR Ingestion, Frozen Schema, Skew & OCR Hygiene (*Google ML Test Score*, Breck et al.; *TFDV*, MLSys):**
   - `BaiduUnlimitedOcrAdapter` (`configs/ocr.toml`, compatible with both Baidu Qianfan Cloud `unlimited-ocr-2` and self-hosted `vLLM/SGLang` `baidu/Unlimited-OCR`) transcribes multi-page legal PDF/image scans (`DocumentPageLoaderAdapter` with strict magic-byte verification) into continuous hierarchical Markdown, parsed deterministically by `LegalMarkdownChunker` into provision-level JSONL records (`traffic-law-qa ocr-ingest`).
   - `CorpusNormalizer.sanitize_ocr_text` automatically repairs systematic OCR corruption defined in `configs/legal_lexicon.toml [ocr_normalizations]` (*"nồng độ còn"* → *"nồng độ cồn"*, *"km/⁄h"* → *"km/h"*, *"xử phạt bô sung"* → *"xử phạt bổ sung"*) during ingestion.
   - `DataQualityAuditor` (`traffic-law-qa dataops-audit`, enforced in CI and Cloud Build) verifies statute/decree volume bounds, fine-bracket coverage (`>= 40%`), chunk length ceilings, and cross-reference resolution across all `837` provisions.

2. **MLOps — Multi-Metric Promotion Gate with Bootstrap 95% Confidence Intervals (*Stanford ARES*, Saad-Falcon et al., NAACL 2024; *Google ML Test Score*):**
   - `MlOpsPromotionGate` (`traffic-law-qa mlops-gate`) enforces simultaneous bounds in `configs/ops.toml [mlops_gate]` across `Recall@5 >= 0.80`, `MRR@5 >= 0.60`, `nDCG@5 >= 0.65`, `Grounding Score >= 0.88`, and `Retrieval p95 <= 500 ms`.
   - Computes non-parametric bootstrap 95% confidence intervals over benchmark case scores, binds SHA-256 digests of both the corpus manifest and embedding configuration, and evaluates all 4 Google ML Test Score readiness pillars (`data_validation`, `model_evaluation`, `infrastructure_reproducibility`, `production_monitoring`) before issuing `PROMOTE` or `BLOCK`.

3. **AIOps & SRE — Dual-Window Multi-Burn-Rate SLOs & Deterministic RCA (*Google SRE Workbook Ch. 6*; *Microsoft RCACopilot*, EuroSys):**
   - `TelemetryAggregator` maintains thread-safe rolling `1h` long and `5m` short windows (`1:12` SRE ratio) for RED metrics (`requests`, `5xx`, `429`, `p50/p95/p99`) plus RAG grounding signals (`zero_citation_ratio`, `cache_hit` count, per-stage `retrieve_ms` and `generate_ms`), exported natively at `GET /metrics` in Prometheus text exposition format.
   - `IncidentDiagnostician` (`GET /ops/diagnostics`) computes dual-window error budget burn rates (`14.4x PAGE`, `3.0x TICKET`) and executes a deterministic fault-localization decision tree (`UPSTREAM_LLM_DEGRADATION`, `VECTOR_STORE_LATENCY_OR_OUTAGE`, `RETRIEVAL_CORPUS_DRIFT`, `TRAFFIC_ABUSE_SPIKE`), returning human-verifiable runbook steps with 100% PII/query redaction.
