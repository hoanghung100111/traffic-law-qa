# Cloud Deployment & Capacity Planning

Traffic Law QA defaults to a **stateless modular monolith on Google Cloud Run** backed by **Managed LLM APIs**, **Qdrant Cloud**, **Memorystore Redis** (Direct VPC Egress), and **PostgreSQL**. Kubernetes and self-hosted GPUs are deliberately avoided until real load tests prove break-even.

![Cloud Infrastructure & Scalability](diagrams/06-cloud-infrastructure.svg)

---

## 1. Deployment Profiles

| Profile | Compute & Scaling | Cache & DB | LLM Inference | Est. Monthly Infra + API | Status |
|---|---|---|---|---|---|
| **1. Local Dev** | Single Uvicorn process (`--role unified`) | In-memory LRU + SQLite | `deepseek/deepseek-flash` (or mock) | `\$0` | **Locally Tested** |
| **2. Economy Cloud** | Cloud Run `1 vCPU / 1 GiB`, `min=0, max=4, conc=40` | In-memory LRU + Neon Starter | `deepseek/deepseek-flash` / `qwen3.7-flash` | `~\$15–\$35/mo` (`< 50k` req/mo) | **Configured Only** |
| **3. Production Cloud (Default)** | Cloud Run `1–2 vCPU / 1–2 GiB`, `min=1, max=10, conc=40` | Memorystore Redis 1 GB (Direct VPC) + Cloud SQL | `deepseek/deepseek-flash` + `qwen3.8-flash` fallback | `~\$95–\$380/mo` (`100k–2M` req/mo) | **Configured Only** |
| **4. Optional Self-Hosted GPU** | Cloud Run API + `1x L4 24 GB` VM (`vLLM` / `SGLang`) | Memorystore Redis + Cloud SQL | `Qwen2.5-14B-Instruct-AWQ` + cloud fallback | `~\$650+/mo` (breaks even `> 3.5M` req/mo) | **Configured Only (Unverified)** |

---

## 2. Capacity Model (Little's Law, Concurrency vs RPS & Provider Quotas)

**Concurrency ≠ RPS ≠ Active Users.** By Little's Law, required concurrency $L = \lambda \cdot W$:

- **Estimated Mixed Service Time ($W$):** Assuming `45%` cache hits (`~15 ms`), `10%` OOS (`~10 ms`), `25%` `EASY` extractive (`~85 ms`), and `20%` `MEDIUM`/`HARD` streamed LLM (`~1.8 s` cloud duration):
  $$W_{\text{avg}} \approx 0.45(0.015) + 0.10(0.010) + 0.25(0.085) + 0.20(1.80) \approx 0.389\text{ s}$$
- **Per-Replica Theoretical I/O Ceiling (`concurrency = 40`, `70%` headroom = `28` slots):**
  - $\lambda_{\text{replica}} \approx 28 / 0.389 \approx 72\text{ RPS/replica}$ *(note: theoretical estimate, NOT cloud-validated; actual sustainable RPS is bounded by upstream LLM provider RPM/TPM quotas and Qdrant RTT)*.
- **Cluster PostgreSQL Connection Budget:**
  - `max_instance_count = 10` × `pool_max_size = 10` = **`100` max cluster DB connections** (fits safely inside Cloud SQL / PgBouncer limits).
- **Provider Quota Protection:** Cloud Run autoscaling does **not** raise upstream LLM provider RPM/TPM limits. Always combine `TokenBudgetTracker` (per-replica TPM cap), `RedisSlidingWindowRateLimiter` (distributed per-IP quota), `AsyncStreamingSingleflight` (stampede coalescing), and `max_instance_count` (hard compute ceiling).

---

## 3. Container & Terraform Hardening

- **Multi-stage [Dockerfile](file:///d:/traffic-law-qa/Dockerfile):** Installs locked `uv.lock` runtime dependencies without dev extras, bundles the verified `data/*.jsonl` corpus (excluded from `.dockerignore` overrides), runs `uv run traffic-law-qa dataops-audit` at **image build time**, and executes as a non-root user.
- **Terraform ([infra/terraform/main.tf](file:///d:/traffic-law-qa/infra/terraform/main.tf)):** Configures Cloud Run v2 `max_instance_request_concurrency`, Direct VPC Egress (`PRIVATE_RANGES_ONLY`) to Memorystore Redis, least-privilege IAM runtime service account, Secret Manager injection, and `/ready` startup/readiness probes.
- **Never run `terraform apply` or provision paid cloud resources without explicit authorization.**
