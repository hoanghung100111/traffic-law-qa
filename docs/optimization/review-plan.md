# Repository review and improvement plan

Work from the current HEAD and preserve existing changes. Verify claims against code; record evidence and limitations. Run relevant quality gates after each group.

1. **Discovery and baseline:** inventory code, deployment, documentation, tests and available tools; record test and benchmark conditions.
2. **Correctness and security:** verify streaming, corpus and graph readiness, cache safety, isolation, authentication and cursors; fix verified problems and add regression tests.
3. **Architecture and maintainability:** check dependency direction, relative imports and cycles, resource lifecycle, duplication, configuration and complexity; retain hexagonal boundaries.
4. **Performance and reliability:** inspect cache, concurrency, cancellation, timeouts, connection reuse and backpressure; measure changes without reducing legal accuracy.
5. **Inference and evaluation:** document managed and self-hosted profiles, supported configurations and reproducible benchmarks; label GPU and provider results not run when unavailable.
6. **Frontend and accessibility:** review the primary interface, SSE, stop/retry, responsive behavior, dialogs and citations; implement and validate feasible improvements.
7. **Infrastructure and operations:** inspect Docker, Terraform, networking, configuration, health checks, observability and rollback; validate locally without deploying paid resources.
8. **Documentation and diagrams:** reconcile both READMEs with implementation, provide maintained architecture sources, deployment guidance, limitations and evidence-backed audit/refactoring reports.
9. **Final verification and review:** run applicable tests, lint, type checks, build and available smoke/benchmark checks; independently review the diff and report outstanding risks and unverified items.
