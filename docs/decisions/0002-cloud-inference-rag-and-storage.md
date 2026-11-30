# ADR-0002: Cloud Inference, Hybrid RAG, Reranking, and Dual-Database Strategy

- **Status:** Accepted
- **Date:** 2026-11-30

## Context
Production cloud deployment on Google Cloud Run requires stateless compute, secret isolation, bounded tail latency, cost control, and grounded Vietnamese legal citations without hallucination.

## Decision
1. **LLM & Embedding Configuration (`configs/inference.toml`, `configs/embedding.toml`):**
   - Route text generation through `LiteLLMGenerationAdapter` with bounded timeout, token ceiling, temperature `0.0`, and configurable model (`LITELLM_MODEL`, default `gemini/gemini-2.0-flash-lite`).
   - Support both `litellm` cloud embeddings (`1Gi` Cloud Run container) and `local_torch` (`AITeamVN/Vietnamese_Embedding`, `4Gi` container) behind `DenseEmbeddingPort`.
2. **Hybrid RAG & Optional Cross-Encoder Reranking (`configs/retriever.toml`):**
   - Combine dense cosine similarity and BM25 sparse lexical matching in Qdrant using Reciprocal Rank Fusion (`RRF`), with prototype-margin source routing (`nghi_dinh` vs `luat` vs `all`) and optional `FastEmbedRerankerAdapter` controlled via `RERANKING_ENABLED`.
   - Enforce non-destructive indexing (`QdrantIndexWriterAdapter` rejects existing collections and `--recreate`) for zero-downtime blue/green collection cutovers.
3. **Stateless Cloud Persistence & Caching (`configs/app.toml`):**
   - Provide `PostgresChatRepository` (`psycopg` v3) for multi-instance Cloud Run deployments alongside `SqliteChatRepository` for local development, both enforcing `WHERE id = ? AND user_id = ?` object-level authorization.
   - Provide fail-open `RedisCacheAdapter` and thread-safe `MemoryCacheAdapter` keyed by `CACHE_VERSION`.

## Consequences
- Cloud Run instances remain completely stateless when paired with PostgreSQL + Qdrant Cloud + Secret Manager.
- Every `/query` response exposes per-stage latency telemetry (`stage_timings_ms`) to pinpoint bottlenecks across cache, classification, retrieval, and LLM synthesis.
