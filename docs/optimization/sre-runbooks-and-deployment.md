# SRE Operational Runbooks, Feature Flags & Safe Deployment / Rollback Guide

## 1. Multi-Window SLOs & Burn-Rate Alert Policy (`configs/ops.toml` & `/metrics`)

| SLO Pillar | Indicator (Prometheus / `/ops/diagnostics`) | Target | Fast-Burn `PAGE` (`5m` + `1h` $\ge 14.4\times$) | Slow-Burn `TICKET` (`5m` + `1h` $\ge 3.0\times$) |
|---|---|---|---|---|
| **Availability** | `1 - (http_5xx / http_requests_total)` | `99.0%` | `5m` & `1h` error rate $\ge 14.4\%$ | `5m` & `1h` error rate $\ge 3.0\%$ |
| **End-to-End Latency** | `traffic_law_qa_latency_ms{quantile="0.95"}` | `95% <= 2,500 ms` | Dual-window slow ratio $\ge 72\%$ | Dual-window slow ratio $\ge 15\%$ |
| **Streaming TTFT** | `traffic_law_qa_ttft_ms{quantile="0.95"}` | `p95 <= 800 ms` | Sustained `p95 > 1,500 ms` for `10m` | Sustained `p95 > 800 ms` for `30m` |
| **Legal Grounding Quality** | `traffic_law_qa_rag_zero_citation_ratio` & `traffic_law_qa_ungrounded_claims_total` | Zero-citation `<= 0.25`; Ungrounded cached `= 0` | Any ungrounded claim cached (`> 0` bug) | `zero_citation_ratio > 0.25` or `ungrounded_claims_total` spike |
| **Overload & Cost Guard** | `traffic_law_qa_admission_rejected_total` & `traffic_law_qa_rate_limited_total` | `429` ratio `<= 0.20`; `503` overload `< 0.01` | Sustained `admission_rejected_total` growth | `429` rate-limited ratio `> 0.20` |

---

## 2. Operational Runbooks (9 Failure Scenarios)

### Runbook 1: High TTFT (`traffic_law_qa_ttft_ms{quantile="0.95"} > 1500 ms`)
1. **Triage:** Query `GET /ops/diagnostics` (with `Authorization: Bearer $OPS_AUTH_TOKEN`). Compare `avg_retrieve_ms` vs. `avg_generate_ms`.
2. **If `avg_retrieve_ms` dominates:** Check Qdrant cluster RTT and verify `RERANKING_ENABLED=false` (or `fast_exit_enabled=true` in `configs/retriever.toml`).
3. **If `avg_generate_ms` dominates:** Upstream LLM prefill queue or cold prefix cache. Switch `LITELLM_MEDIUM_MODEL` / `LITELLM_MODEL` to `gemini/gemini-2.0-flash-lite` or verify `--enable-prefix-caching` / `--enable-chunked-prefill` on self-hosted `vLLM`/`SGLang`.

### Runbook 2: High TPOT / Choppy Stream (`traffic_law_qa_tpot_ms_avg > 80 ms`)
1. **Triage:** Check `traffic_law_qa_active_streams` and GPU KV-cache utilization (if self-hosted).
2. **Mitigation:** On self-hosted `vLLM`/`SGLang`, if active sequences `>= 32` and speculative decoding is enabled, **disable speculative decoding** (remove `--speculative-*` flags) and verify `--kv-cache-dtype=fp8`. On Managed API, route `MEDIUM` tier to `LITELLM_MEDIUM_MODEL=gemini/gemini-2.0-flash-lite`.

### Runbook 3: Self-Hosted GPU OOM (`CUDA out of memory`)
1. **Triage:** Inspect `vLLM`/`SGLang` container logs for KV allocation failure or activation spike during long prompts.
2. **Mitigation:** Lower `--max-num-seqs` from `64 → 32`, lower `--max-model-len` from `8192 → 4096` (our `max_context_tokens=2400` + `max_output_tokens=1024` fits inside `4096`!), or switch Cloud Run `LITELLM_API_BASE=""` to fail over immediately to Managed Gemini via LiteLLM.

### Runbook 4: Qdrant Latency or Outage (`VECTOR_STORE_LATENCY_OR_OUTAGE`)
1. **Triage:** `GET /ready` returns `503` with `{"qdrant_ok": false}`.
2. **Behavior & Mitigation:** L1 RAM + L2 Redis exact & semantic caches continue serving hot queries in `<2 ms`. Check Qdrant Cloud status, verify region co-location (`asia-southeast1`), and if a recent shadow collection swap degraded HNSW latency, roll back atomically in `0 ms`:
   ```bash
   uv run traffic-law-qa switch-alias --alias traffic_law_vn --target <previous_versioned_collection>
   ```

### Runbook 5: Redis Cache Outage
1. **Behavior:** `TieredAnswerCacheAdapter`, `DistributedGuardedSemanticCache`, and `RedisSlidingWindowRateLimiter` automatically degrade cleanly (`socket_timeout_seconds = 0.25`) to bounded process-local L1 memory without throwing `500` errors.
2. **Mitigation:** Verify Cloud Run Direct VPC Egress (`vpc_access` subnet IP exhaustion) and Memorystore instance health. Temporarily set `CACHE_BACKEND=memory` if Memorystore maintenance exceeds `15m`.

### Runbook 6: LLM Provider Rate Limit (`429`) or `503` Outage (`UPSTREAM_LLM_DEGRADATION`)
1. **Behavior:** `LiteLLMGenerationAdapter` automatically fails over to `LITELLM_FALLBACK_MODEL` when configured; if all LLM providers fail before streaming starts, `AnswerQueryUseCase` automatically degrades to **deterministic verified extractive citations** (`LegalAnswerFormatter.format_direct_answer`) so users still receive exact statutory text and fine brackets!
2. **Mitigation:** Verify `SINGLEFLIGHT_ENABLED=true` is active to prevent duplicate stampedes, rotate/increase provider quota, or promote `LITELLM_FALLBACK_MODEL` as primary.

### Runbook 7: Cold Start Regression
1. **Triage:** Check Cloud Run revision startup logs and container startup duration.
2. **Mitigation:** Ensure `EMBEDDING_PROVIDER=litellm` (or pre-warmed `fastembed`) in Cloud Run rather than `local_torch` (which loads multi-hundred-MB PyTorch weights on startup), verify `min_instance_count >= 1` and `startup_cpu_boost = true` in `infra/terraform/main.tf`.

### Runbook 8: Unexpected Cost Spike
1. **Triage:** Inspect `traffic_law_qa_cache_hit_ratio`, `traffic_law_qa_rate_limited_total`, and query class distribution (`complex_legal` vs `simple_legal`).
2. **Mitigation:** Confirm `EXPOSE_INTERNAL_IN_UNIFIED=false` so `/run` cannot be called directly; lower `query_rate_limit_per_minute` (`30 → 15`); ensure `JEV_ESCALATION_ONLY=true`; cap `max_instance_count` in Terraform.

### Runbook 9: Legal Accuracy Regression / Corpus Drift (`RETRIEVAL_CORPUS_DRIFT`)
1. **Triage:** Check `traffic_law_qa_ungrounded_claims_total` and `traffic_law_qa_rag_zero_citation_ratio`.
2. **Mitigation:**
   - Run `uv run traffic-law-qa dataops-audit` and `uv run traffic-law-qa mlops-gate`.
   - Repoint Qdrant alias `traffic_law_vn` to the last verified collection (`switch-alias`) and bump `CACHE_VERSION` (`v1 → v2`) to flush stale cached answers instantaneously across all replicas.

---

## 3. Feature Flags & Configuration Reference

| Feature Flag / Env Var | Config Location | Default | Rollback / Disable Value | Purpose |
|---|---|---|---|---|
| `SEMANTIC_CACHE_ENABLED` | `configs/app.toml` `[cache]` | `false` | `false` | Enables experimental L1+Redis semantic cache; validate false hits before enabling |
| `SINGLEFLIGHT_ENABLED` | `configs/app.toml` `[cache]` | `true` | `false` | Coalesces concurrent identical cache-miss queries into `1` upstream call |
| `CACHE_VERSION` | `configs/app.toml` `[cache]` | `"v1"` | Bump (`"v2"`) | Instantaneous global exact + semantic cache invalidation |
| `MAX_CONCURRENT_REQUESTS` | `configs/app.toml` `[server]` | `64` | Raise (`256`) | Bounded ASGI admission semaphore (`503` + `Retry-After: 2` on saturation) |
| `EXPOSE_INTERNAL_IN_UNIFIED` | `configs/app.toml` `[server]` | `false` | `true` | Unmounts `/encode`, `/retrieve`, `/run` from public unified service |
| `OPS_AUTH_TOKEN` | `configs/app.toml` `[security]` | `""` (open local) | Unset `""` | Enforces constant-time Bearer token auth on `/metrics` & `/ops/diagnostics` |
| `INTERNAL_SHARED_TOKEN` | `configs/app.toml` `[security]` | `""` | Unset `""` | Guards internal `/encode`, `/retrieve`, `/run` routes |
| `TRUSTED_PROXY_HOPS` | `configs/app.toml` `[security]` | `0` (`1` on Cloud Run) | `0` | Prevents `X-Forwarded-For` IP spoofing against rate limiter |
| `JEV_ESCALATION_ONLY` | `configs/classifier.toml` | `true` | `false` | Calls TypeSafe `Jev` WAN API only when local conformal margin is uncertain |
| `LITELLM_MEDIUM_MODEL` | `configs/inference.toml` | `None` (uses `model`) | `""` | Routes `MEDIUM` comparative queries to a faster/cheaper model |
| `LITELLM_FALLBACK_MODEL` | `configs/inference.toml` | `None` | `""` | Automatic backup LLM when primary model returns `429`/`503`/timeout |
| `LITELLM_API_BASE` | `configs/inference.toml` | `None` | `""` | Points LiteLLM at self-hosted `vLLM` / `SGLang` GPU cluster |

---

## 4. Safe Deployment & Zero-Downtime Rollback Procedure

### Pre-Promotion Gates (All Must Pass)
```bash
uv lock --check
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run traffic-law-qa dataops-audit
uv run pytest --cov=traffic_law_qa --cov-fail-under=80
uv run python benchmarks/run_production_benchmark.py
cd frontend && npm ci && npm run build && npm run test:integration
```

### Atomic Rollout & Rollback
1. **Shadow Collection Indexing (When Embedding Model or Corpus Changes):**
   - Index into `traffic_law_vn__{model}__{dim}d__{sha8}` (never overwrite live collection).
   - Run `uv run traffic-law-qa mlops-gate` (`decision == "PROMOTE"`).
   - Cut over atomically via `uv run traffic-law-qa switch-alias --alias traffic_law_vn --target <new_collection>`.
2. **Canary Cloud Run Revision:**
   - Deploy new immutable `image_digest` at `10%` traffic split (`gcloud run services update-traffic --to-revisions=NEW=10,OLD=90`).
   - Monitor `/ops/diagnostics` for `15m` (`severity == "HEALTHY"`, `ungrounded_claims == 0`).
   - Promote to `100%`.
3. **1-Command Rollback:**
   - **Application Rollback:** Shift `100%` Cloud Run traffic back to previous revision digest (`< 10 seconds`).
   - **Vector Index Rollback:** `uv run traffic-law-qa switch-alias --alias traffic_law_vn --target <previous_collection>` (`0 ms` atomic swap).
   - **Cache Flush:** Increment `CACHE_VERSION` env var (note: cache namespace already auto-versions by `cache_version:model_sha8:prompt_sha8`, preventing cross-generation pollution automatically!).
