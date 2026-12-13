# Traffic Law QA — Documentation Index

Single Source of Truth for architecture, systems optimization, benchmarks, deployment, and operations.

## Navigation (Diátaxis Framework)

| Quadrant | Guide | Audience | Contents |
|---|---|---|---|
| **Explanation** | [Architecture](architecture.md) | Recruiters, Architects, Engineers | C4 boundaries, Hexagonal invariants, critical path, routing |
| **Explanation** | [Systems Optimization](optimization.md) | Principal / Backend / AI Engineers | 11 engineering mindsets (`Problem → Mechanism → Trade-off → Evidence`) |
| **Reference** | [Evaluation & Benchmarks](evaluation.md) | AI Engineers, Reviewers | Real corpus ablation, local async SSE sweeps, FinOps cost matrix |
| **How-To** | [Deployment & Capacity](deployment.md) | Cloud / DevOps Engineers | Local, Economy Cloud, Production Cloud (Managed API), Little's Law |
| **How-To** | [Operations & SRE Runbooks](operations.md) | SREs, On-Call Engineers | Observability, DataOps/MLOps promotion gates, incident rollback |
| **Tutorial / How-To** | [Developer Guide](development.md) | Contributors | Quality gates, Hexagonal AST tests, regenerating diagrams & charts |
| **Visual Reference** | [Diagrams & Charts](diagrams/README.md) | All Readers | 8 editorial SVGs + 3 data-driven benchmark charts |
| **History** | [Architecture Decision Records](decisions/) | Architects | ADR-0001 through ADR-0006 |

---

## Standardized Status Taxonomy

Every claim across this repository uses one of seven explicit maturity labels:

- **Implemented:** Present in `src/` or `frontend/` and wired into runtime execution.
- **Locally Tested:** Verified by automated unit/integration/contract tests (`pytest`, `node --test`).
- **Mock Benchmark:** Measured locally against a deterministic timed LLM mock (explicitly never claimed as cloud RTT).
- **Real API Validated:** Executed against live upstream LLM provider APIs with real credentials.
- **Cloud Validated:** Executed on live Google Cloud Run + Memorystore Redis + Cloud SQL.
- **Configured Only:** IaC / manifests / profiles checked in, not yet applied to paid cloud or GPU hardware.
- **Proposed:** Planned future enhancement not yet implemented.

---

## Documentation Consolidation Log

Fragmented per-iteration reports (`docs/optimization/*` and `docs/jev-classification.md`) were audited and consolidated into the single-source guides above (full historical snapshots remain in Git history):

| Legacy File | Action | Canonical Destination |
|---|---|---|
| `docs/optimization/system-audit.md` | **MERGED & DELETED** | [Architecture](architecture.md) + [Optimization](optimization.md) |
| `docs/optimization/bottleneck-analysis-and-benchmarks.md` | **MERGED & DELETED** | [Evaluation](evaluation.md) + [Optimization](optimization.md) |
| `docs/optimization/cloud-gpu-cost-and-capacity.md` | **MERGED & DELETED** | [Deployment](deployment.md) + [Evaluation](evaluation.md) |
| `docs/optimization/v2-capacity-finops-and-gpu.md` | **MERGED & DELETED** | [Deployment](deployment.md) + [Evaluation](evaluation.md) |
| `docs/optimization/v3-managed-api-and-streaming.md` | **MERGED & DELETED** | [Optimization](optimization.md) + [Evaluation](evaluation.md) |
| `docs/optimization/sre-runbooks-and-deployment.md` | **MERGED & DELETED** | [Operations](operations.md) + [Deployment](deployment.md) |
| `docs/optimization/refactoring-report.md` | **MERGED & DELETED** | [Architecture](architecture.md) + [Development](development.md) |
| `docs/optimization/review-findings.md` & `review-plan.md` | **MERGED / DELETED** | Resolved in code; summary in [Optimization](optimization.md) |
| `docs/jev-classification.md` | **MERGED & DELETED** | [Architecture](architecture.md#3-adaptive-4-tier-routing--jev-escalation) |
| `docs/decisions/0001`–`0006` | **KEPT** | [ADR Directory](decisions/) |
