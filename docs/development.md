# Developer Guide

## 1. Local Setup

```bash
# Install locked Python 3.11 dependencies
uv sync --locked
cp .env.example .env

# Install frontend dependencies
cd frontend && npm ci

# Or launch the full stack (Qdrant + Redis + Postgres + Backend + Frontend) in one command:
docker compose up --build
```

---

## 2. Required Quality Gates (Definition of Done)

Every pull request must pass all backend, frontend, architecture, and documentation gates:

```bash
# Backend lint, format, strict type check, and lockfile check
uv lock --check
uv run ruff check .
uv run ruff format --check .
uv run mypy src

# Corpus integrity audit (837 chunks, 0 unresolved cross-references)
uv run traffic-law-qa dataops-audit

# Unit, integration, security, lossless streaming, and Hexagonal AST invariants (>= 80% coverage)
uv run pytest --cov=traffic_law_qa --cov-fail-under=80

# Documentation & SVG integrity gate (UTF-8, broken relative links, XML validity)
uv run python scripts/check_docs.py

# Frontend build & Next.js BFF integration tests
cd frontend && npm run build && npm run test:integration
```

---

## 3. Architecture Invariants (`tests/unit/test_architecture_invariants.py`)

- `domain/`: stdlib + `domain` only (zero framework or third-party imports).
- `ports/`: stdlib + `domain` + `ports` only.
- `application/`: stdlib + `domain` + `ports` + `application` only.
- `adapters/`: never imports `application` or `bootstrap`.
- Zero circular dependencies across all absolute and relative imports (verified by DFS cycle detection).
- No `print()` calls inside `src/`; no grab-bag modules (`utils.py`, `helpers.py`, `common.py`, `misc.py`).

---

## 4. Regenerating Diagrams & Benchmark Charts

All architecture diagrams and benchmark charts are generated deterministically from source code and checked-in JSON artifacts:

```bash
uv run python scripts/generate_diagrams_and_charts.py
uv run python scripts/check_docs.py
```

Whenever runtime architecture, routing, model configuration, or benchmarks change, update the corresponding canonical guide under `docs/` and regenerate the SVGs before opening a PR.
