# ADR-0001: Hexagonal Ports-and-Adapters Modular Architecture

- **Status:** Accepted
- **Date:** 2026-11-30

## Context
The initial repository split code across four ad-hoc microservice directories (`services/*`) and mixed Python scripts directly inside resource directories (`data/*.py`, `eval/*.py`), coupling domain rules to PyTorch, NumPy, SQLite, Redis, and HTTP clients. Deploying four separate containers increased cold-start latency, IAM complexity, and cloud cost without measured traffic justification.

## Decision
1. Reorganize the entire backend into a strict **Hexagonal (Ports & Adapters)** package under `src/traffic_law_qa/`:
   - `domain/`: Pure Python standard-library entities, value objects, intent/source cosine routers, citation formatters, cursor codecs, corpus validators, and evaluation scorers.
   - `ports/`: Minimal `Protocol` contracts isolating persistence, caching, embeddings, hybrid search, reranking, LLM generation, authentication, and rate limiting.
   - `application/`: Use cases orchestrating business flows and recording per-stage latency (`cache_ms`, `classify_ms`, `retrieve_ms`, `generate_ms`, `total_ms`).
   - `adapters/`: Infrastructure implementations with one cohesive responsibility per file.
   - `bootstrap.py`: The single composition root wiring ports to adapters for either **Unified Cloud Run mode** (single container, zero internal network hops) or **Distributed mode** (`gateway`, `retriever`, `embedder`, `agent`).
2. Enforce strict resource separation: `configs/` (`.toml`, `.json`, `.sql`), `prompts/` (`.txt`, `.toml`), and `data/` (`.jsonl`, `.json`) hold zero Python source files and are validated fail-fast at startup via Pydantic.

## Consequences
- Swapping SQLite for Cloud SQL PostgreSQL, local PyTorch embeddings for LiteLLM cloud embeddings, or Redis for in-memory caching requires zero changes in `domain/` or `application/`.
- Automated AST architecture tests (`tests/unit/test_architecture_invariants.py`) fail CI immediately if any outer-layer or third-party import leaks into `domain/` or `application/`.
