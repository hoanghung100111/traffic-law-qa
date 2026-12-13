# Engineering Guidance (`AGENTS.md`)

All human and AI contributors working in `traffic-law-qa` must follow these repository-wide standards.

## 1. Architecture Boundaries (Enforced in CI)
- **Strict Hexagonal Dependency Direction (`tests/unit/test_architecture_invariants.py`):**
  - `src/traffic_law_qa/domain/`: Python 3.11 stdlib + `domain` only. Zero framework or third-party imports.
  - `src/traffic_law_qa/ports/`: Python 3.11 stdlib + `domain` + `ports` only (`typing.Protocol` contracts).
  - `src/traffic_law_qa/application/`: Python 3.11 stdlib + `domain` + `ports` + `application` only.
  - `src/traffic_law_qa/adapters/`: External libraries + `domain` + `ports` + `adapters` only (never import `application` or `bootstrap`).
  - `bootstrap.py` and `rag_wiring.py`: Sole Composition Root.
- **Zero Circular Dependencies:** Verified automatically across absolute and relative imports by DFS cycle detection.
- **No Grab-Bag Modules or Stray `print()`:** Do not create `utils.py`, `helpers.py`, `common.py`, or `misc.py`; use `logging` instead of `print()` inside `src/`.

## 2. Legal Correctness Constraints (Non-Negotiable)
- Never trade legal correctness for latency.
- Ground every citation, article number (`Điều`), clause (`Khoản`), fine bracket (`VND`), and license point deduction in retrieved provisions from the current corpus (`Law 35/2024/QH15`, `Law 36/2024/QH15`, `Decree 168/2024/NĐ-CP`, effective `01/01/2025`).
- Do **not** assume vector cosine similarity proves legal equivalence. Semantic caching remains **disabled by default** (`semantic_enabled = false`) and must only be enabled after corpus-wide hard-negative verification.
- Never cache incomplete, aborted, errored, or post-generation unverified answers.

## 3. Security & API Contracts
- Preserve backward-compatible HTTP schemas (`extra="forbid"`, `16 KiB` body limit).
- Enforce per-user BOLA (`(id, user_id)`) checks on every chat resource access.
- Treat pagination cursors, headers (`X-Forwarded-For`, `Idempotency-Key`), retrieved OCR text, and LLM outputs as untrusted input.
- Never mount unauthenticated internal routes (`/encode`, `/retrieve`, `/run`) in public `unified` mode by default.

## 4. Dependencies & Infrastructure
- Use `uv` and `uv.lock`; justify any new dependency before adding it.
- Prefer the `unified` modular monolith on Cloud Run over microservices or Kubernetes unless load tests prove independent scaling is required.
- **Never** run `terraform apply`, create paid cloud resources, send load tests to production, or `git push` without explicit user authorization.

## 5. Verification & Honesty (Definition of Done)
- Never claim `production validated` accuracy, latency, or GPU throughput without reproducible measurements. Always state the environment and distinguish mocked from real provider measurements.
- Run all applicable gates before completing any change:
  - Backend: `uv lock --check`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy src`, `uv run traffic-law-qa dataops-audit`, `uv run pytest --cov=traffic_law_qa --cov-fail-under=80`
  - Docs & Diagrams: `uv run python scripts/check_docs.py` (regenerate SVGs via `uv run python scripts/generate_diagrams_and_charts.py` whenever architecture, routing, or benchmarks change)
  - Frontend: `cd frontend && npm run build && npm run test:integration`
- Maintain Single Source of Truth documentation: update `README.md`, `README.vi.md`, and the canonical guides under `docs/` (`architecture.md`, `optimization.md`, `evaluation.md`, `deployment.md`, `operations.md`, `development.md`) instead of creating fragmented per-iteration reports. Report any check that could not be executed.
