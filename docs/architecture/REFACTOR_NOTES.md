# RAG refactor: initial safety and data-contract changes

Profile: P2 + AX, assumed pending production requirements. This is an incremental
change, not a production readiness assessment or a complete hexagonal migration.

Input: a legal question and versioned legal chunks. Process: exact cache lookup,
embedding, routing, retrieval and optional synthesis. Output: answer and citations.
Exceptions: cache failures must not block a request; dependency failures must not
be represented as verified legal facts. Preserve the existing HTTP response shape.

Decision: retain the existing services and use an exact, versioned cache instead
of unvalidated semantic equivalence. Semantic vector search was considered but
would need an evaluated equivalence policy, a bounded vector index and invalidation.
No latency improvement is claimed without measurements. A cache hit now avoids
embedding; misses add one bounded Redis request.

Data contract: Qdrant payloads now include full `text`, while older records fall
back to `text_preview`. Indexing and serving obtain dimension from model config.
Reindex into a new `QDRANT_COLLECTION`, validate counts, dimensions, retrieval
and legal evaluation, then switch readers and increment `CACHE_VERSION` together.
Retain the old collection and previous images for rollback; do not use
`--recreate` on a live collection. Upsert does not delete removed records.

Relevant rule areas: CORE/ARC (incremental architecture), DAT (versioned data),
REL (cache failure), PER (measure latency), SEC (remove public cache flush), AX
(grounding and evaluation). Full rule-by-rule compliance remains unassessed.

Open blockers before cloud use: internal Cloud Run services need authenticated
service-to-service calls and IAM; Redis needs network connectivity; secrets need
managed delivery; Cloud Build deploy/evaluation ordering and missing baseline
need correction; dependency versions and image builds need verification; corpus
freshness, legal validity, quality and prompt-injection defenses need evaluation.
Define load, p95/p99, cost, alerting, backup and rollback targets using actual
traffic and deployment constraints. Current agent fallback and rewrite behavior
also require a failure-mode review before claiming legal answer reliability.
