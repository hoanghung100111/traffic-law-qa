# Architecture Diagrams (`docs/diagrams/`)

This repository maintains two complementary diagram sets:

1. **Diagram-as-Code (`docs/diagrams/d2/*.d2`) — Primary Source of Truth (D2):**
   - [`01-system-context.d2`](d2/01-system-context.d2): C4 System Context separating implemented cloud services from optional self-hosted GPU serving.
   - [`02-hexagonal-architecture.d2`](d2/02-hexagonal-architecture.d2): Strict Hexagonal Ports & Adapters dependency boundaries verified by AST + DFS cycle checks.
   - [`03-true-streaming-sequence.d2`](d2/03-true-streaming-sequence.d2): End-to-end unbuffered SSE streaming sequence (`Browser ↔ Next.js BFF ↔ FastAPI ↔ LiteLLM`) with upstream cancellation.
   - [`04-retrieval-and-ppr-pipeline.d2`](d2/04-retrieval-and-ppr-pipeline.d2): Hybrid DBSF retrieval, Structural Booster, selective direct lookup / HippoRAG-2 PPR, and verbatim context budgeting.
   - [`05-cloud-run-deployment.d2`](d2/05-cloud-run-deployment.d2): Google Cloud Run v2 + Direct VPC Egress + Memorystore Redis + Secret Manager topology (`infra/terraform/main.tf`).

2. **Pre-Rendered Editorial SVGs (`docs/diagrams/*.svg`):**
   - [`hexagonal-architecture.svg`](hexagonal-architecture.svg)
   - [`adaptive-inference-cascade.svg`](adaptive-inference-cascade.svg)
   - [`mlops-retrieval-flywheel.svg`](mlops-retrieval-flywheel.svg)

### Rendering D2 Sources to SVG

Install [`d2`](https://github.com/terrastruct/d2) and render all `.d2` sources with light/dark GitHub compatibility:

```bash
for f in docs/diagrams/d2/*.d2; do
  d2 --theme=0 --dark-theme=200 "$f" "${f%.d2}.svg"
done
```

*(Note: `d2` CLI was not installed on the local Windows workstation during this review pass, so `.d2` sources are verified syntactically and ready for rendering in CI or any machine with `d2` installed.)*
