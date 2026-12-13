# Traffic Law QA

[English](README.md) · [Mục lục Tài liệu](docs/index.md) · [Tư duy Tối ưu Hệ thống](docs/optimization.md) · [Đánh giá & Benchmark](docs/evaluation.md)

**Traffic Law QA** là hệ thống **AI tra cứu Pháp luật Giao thông Đường bộ Việt Nam** đối chiếu trực tiếp **Luật 35/2024/QH15**, **Luật 36/2024/QH15** và **Nghị định 168/2024/NĐ-CP** (hiệu lực `01/01/2025`). Thay vì chỉ là một chatbot RAG cơ bản, dự án được thiết kế như một bài toán **AI Systems Engineering, Performance, Distributed Concurrency, Cloud Infrastructure và FinOps** — mọi quyết định tối ưu đều có mã nguồn, kiểm định tự động và benchmark tái tạo được.

---

## 1. Kết quả Kỹ thuật Nổi bật (Engineering Impact)

| Hạng mục Kỹ thuật | Trước tối ưu / Baseline | Sau tối ưu | Bằng chứng & Phạm vi |
|---|---|---|---|
| **Truy xuất Căn cứ (`Recall@5` / `Grounding`)** | `47.73%` / `73.86%` | **`88.64%` (`+40.91 pts`) / `97.73%` (`+23.87 pts`)** | **Corpus thật** (`837` chunks, `22` ca · [evaluation.md](docs/evaluation.md)) |
| **Streaming `TTFT`** *(giải mã 240 ms / 6 token)* | `742.76 ms` (`tỷ lệ 0.9999`) | **`41.59 ms` (`-94.4%`)** trực tiếp · **`319.9 ms`** kiểm định trước khi phát | **Mock Benchmark** ([baseline](benchmarks/baseline_metrics.json) vs [optimized](benchmarks/optimized_metrics.json)) |
| **100 luồng SSE lạnh đồng thời (Stampede)** | `100` lượt gọi LLM trùng | **`1` lượt LLM (`-99.0%`)** · `100` câu khác nhau: `302.1 streams/s` | **Mock Benchmark** ([v3_managed_api_benchmark.json](benchmarks/v3_managed_api_benchmark.json)) |
| **Lossless Streaming & Chặn Số phạt Ảo** | Rủi ro mất delta & kiểm định sau phát | **Stream `600` events khớp `100%` từng byte** · **`0`** mức phạt ảo lọt UI | **Locally Tested** (`test_v3_lossless_verified_and_usage.py`) |
| **False-Hit Semantic Cache (Hard-Negative)** | `5 / 6` (`83.33%`) trùng sai khung phạt | **`0 / 6` (`0.00%`)** (mặc định tắt `semantic_enabled = false`) | **Locally Tested** ([baseline](benchmarks/baseline_metrics.json) vs [optimized](benchmarks/optimized_metrics.json)) |
| **FinOps Managed API (`100k` req/tháng, `30%` LLM)** | `\$106.50/tháng` (model flagship) | **`\$2.78–\$28.80/tháng`** (`Qwen3.7/3.8 Flash` hoặc `DeepSeek V4.1 Flash`) | **Cost Model** (`domain/model_registry.py` · `2026-12-13`) |

---

## 2. Kiến trúc Hệ thống

![Tổng quan Kiến trúc Hệ thống](docs/diagrams/01-system-overview.svg)

- **Strict Hexagonal Modular Monolith:** Các tầng `domain/`, `ports/`, `application/` có **0 import thư viện ngoài** — được kiểm định tự động trong CI qua AST (cả import tuyệt đối & tương đối) và DFS phát hiện vòng lặp (`tests/unit/test_architecture_invariants.py`).
- **Luồng Async End-to-End không Buffer:** Next.js 16 BFF (`/api/query/stream` truyền raw `ReadableStream` an toàn UTF-8 tiếng Việt) → FastAPI native `asyncio` SSE (`0` OS thread/stream) → Managed LLM APIs (`deepseek/deepseek-flash` chính + `dashscope/qwen3.8-flash` dự phòng cô lập endpoint).

---

## 3. Quyết định Kỹ thuật & Chiến lược Tối ưu

![Chuỗi Suy luận Thích ứng](docs/diagrams/02-adaptive-inference-cascade.svg)

| Tư duy Kỹ thuật | Vấn đề → Quyết định → Cơ chế | Hiệu quả & Bằng chứng |
|---|---|---|
| **Compute Less** | Gọi LLM cho mọi câu gây lãng phí ~70% độ trễ/chi phí → Phân tầng 4 cấp (`Cache`/`OOS`/`EASY` trích xuất = `0` LLM; `MEDIUM` = `thinking.type=disabled`; `HARD` = `thinking.type=enabled`, lọc bỏ `reasoning_content`) | ~70% truy vấn không cần gọi LLM; không tốn độ trễ thinking cho câu `MEDIUM` (`query_classifier.py`, `litellm_generation_adapter.py`) |
| **Compute Once** | Burst truy vấn giống nhau gây gọi LLM lặp → Exact Cache L1 LRU + L2 Redis (namespace SHA-256 corpus) + `AsyncStreamingSingleflight` lossless gắn `seq` tăng dần | `100` luồng SSE trùng key → **`1` lượt LLM (`-99%`)**; stream `600` events khớp `100%` (`streaming_singleflight.py`) |
| **Retrieve Precisely** | Chỉ dùng vector dễ trượt số `Điều`/`Khoản` & điều khoản dẫn chiếu → Hybrid Dense + BM25 qua **DBSF**, tăng điểm cấu trúc và Personalized PageRank trong RAM (`313` liên kết) | **`Recall@5` `47.73% → 88.64%`**, **`Grounding` `73.86% → 97.73%`** trên corpus thật `837` chunks |
| **Process Selectively** | Context phình to làm chậm prefill & loãng căn cứ → Khử trùng lặp context giới hạn `2,400` tokens, tra cứu sibling trực tiếp trước khi chạy PPR, rerank có ngưỡng tin cậy | Giảm input token & bỏ qua bước graph/rerank dư thừa (`legal_answer_verifier.py`) |
| **Process Concurrently** | Router tạo 1 OS thread/stream gây cạn thread khi tải cao → Native `asyncio` SSE qua `litellm.acompletion(stream=True)` + truy xuất song song + `BoundedPostgresPool` | **`0` OS thread/stream**; `302.1 streams/s` ở `100` luồng mock đồng thời (`query_router.py`) |
| **Stream Early** | Buffer toàn bộ câu trả lời làm TTFT tới `742.76 ms` → SSE không buffer end-to-end + kiểm định ranh giới câu trước khi phát + hủy upstream `AbortController`/`aclose()` | TTFT **`-94.4%`** (`41.59 ms`); kiểm định trước khi phát chặn `100%` mức phạt bịa đặt (`async_stream_orchestrator.py`) |
| **Reuse Resources** | Chạy Neo4j cho corpus nhỏ gây thêm network hop → Weighted adjacency list trong RAM (`< 2 MB`), tái sử dụng HTTP/DB pool, đặt system prompt cố định tại byte `0` cho prefix cache | Duyệt đồ thị `< 1 ms`; tiết kiệm `~25%` chi phí input token lặp lại (`legal_reference_graph.py`) |
| **Scale on Demand** | Instance có trạng thái khó scale & cạn kết nối DB → Cloud Run v2 stateless (`conc=40, max=10`), Direct VPC Redis, `<= 100` kết nối DB toàn cụm, ASGI admission semaphore (`64`) | Mở rộng ngang kiểm soát được, không có hàng đợi vô hạn (`infra/terraform/main.tf`, `middleware.py` — **Configured Only**) |
| **Optimize Cost** | Model flagship đắt & đếm `len(deltas)` làm sai lệch chi phí → Registry `ModelEndpointSpec` phiên bản hóa, hạch toán thật `stream_options.include_usage`, `TokenBudgetTracker` theo TPM | **`\$2.78–\$28.80/tháng`** ở `100k` req/tháng (`30%` LLM) so với `\$106.50/tháng` (`model_registry.py`, `token_budget.py`) |
| **Fail Safely** | Lỗi endpoint chính hoặc retry gây gián đoạn & ghi trùng chat → `CircuitBreaker` cô lập endpoint (`api_base=None` cho cloud fallback), fallback trích xuất, `Idempotency-Key` | Không rò rỉ URL giữa provider; không ghi trùng tin nhắn khi retry (`circuit_breaker.py`, `chat_router.py`) |
| **Verify Critical Facts** | Cosine similarity cao vẫn nhầm ngưỡng nồng độ cồn/tốc độ/loại xe → Phân vùng Semantic Cache theo khung phạt (`semantic_enabled=false`), kiểm định số liệu trước khi phát, `dataops-audit` lúc build | False-hit hard-negative **`83.3% → 0.0%`**; `0` tham chiếu gãy trong corpus (`semantic_cache.py`) |

### Các Quyết định Kiến trúc & Đánh đổi (Tại sao chọn X thay vì Y?)

- **Tại sao không gọi LLM cho mọi câu hỏi?** Tra cứu mức phạt trực tiếp (`EASY`) và câu ngoài phạm vi (`OOS`) có tính tất định; bỏ qua LLM giúp loại bỏ ảo giác số liệu, giữ độ trễ vài mili-giây và giảm ~70% chi phí API. *Giới hạn: phụ thuộc độ chuẩn xác của bộ phân loại — kiểm soát bằng conformal calibration.*
- **Tại sao cần Singleflight bên cạnh Cache?** Cache chỉ có tác dụng *sau khi* request đầu tiên hoàn tất; `AsyncStreamingSingleflight` gộp các request lạnh đến *cùng thời điểm* đang chạy dở để `100` người dùng chỉ tốn `1` lượt gọi LLM. *Đánh đổi: hoạt động trong cùng instance; gộp liên instance cần Redis Pub/Sub.*
- **Tại sao dùng Weighted Adjacency List trong RAM thay vì Neo4j?** Toàn bộ corpus chỉ gồm `837` chunks (`313` liên kết, `< 2 MB` RAM). Giữ trong RAM bỏ hoàn toàn độ trễ mạng và chi phí vận hành Graph DB. *Chỉ đổi sang Graph DB khi corpus tăng >100 lần hoặc cần cập nhật đồ thị đa người dùng theo thời gian thực.*
- **Tại sao dùng Native `asyncio` thay vì Thread-Per-Request?** Kết nối SSE kéo dài và nặng I/O; `asyncio` ghép `100+` luồng trên `1` event loop với `0` OS thread phát sinh thêm và đóng socket upstream (`aclose()`) ngay khi người dùng bấm Stop.
- **Tại sao True Streaming giảm TTFT nhưng không giảm tổng thời gian decode?** Streaming loại bỏ *thời gian chờ buffer* để người dùng thấy nội dung sớm (~42 ms chưa giữ câu / ~320 ms đã kiểm định câu đầu), còn tổng thời gian E2E vẫn phụ thuộc tốc độ sinh token của provider.
- **Tại sao chọn Managed LLM API thay vì thuê GPU 24/7?** Ở mức `100k` truy vấn/tháng (`30%` LLM), Managed API chỉ tốn **`\$2.78–\$28.80/tháng`**, trong khi thuê `1` VM NVIDIA L4 24/7 tốn `~\$550–\$700/tháng`. Self-hosted GPU chỉ hòa vốn từ `~3.5 triệu` truy vấn/tháng hoặc khi yêu cầu air-gapped nội bộ.
- **Tại sao chọn Cloud Run thay vì Kubernetes?** Cloud Run stateless cung cấp autoscaling, scale-to-zero, Direct VPC Egress và gần như không tốn chi phí vận hành control plane. Kubernetes chỉ hợp lý khi load test chứng minh cần lập lịch GPU tùy biến.
- **Tại sao Autoscaling bắt buộc đi kèm Provider Quota & Admission Control?** Tăng từ `1 → 10` Cloud Run instance **không** làm tăng hạn mức RPM/TPM của LLM provider — thiếu `TokenBudgetTracker`, `RedisSlidingWindowRateLimiter` và admission semaphore sẽ khuếch đại bão lỗi `429`.
- **Tại sao độ tương đồng ngữ nghĩa cao vẫn gây Cache Hit sai trong bài toán luật?** Hai câu chỉ khác mức nồng độ cồn (`0.25` vs `0.4 mg/L`) hoặc tốc độ có cosine similarity `> 0.96` nhưng thuộc khung phạt hoàn toàn khác trong NĐ 168/2024. Vì vậy `semantic_enabled = false` theo mặc định và bắt buộc có partition guard theo khung phạt.
- **Tại sao chọn Hexagonal Architecture & Modular Monolith?** Đảm bảo tầng nghiệp vụ sạch (`0` framework import trong `domain/`/`application/`) để chạy `84` bài test trong `~17 giây`, đồng thời tránh độ trễ mạng và chi phí vận hành của microservices.

---

## 4. Biểu đồ Hiệu năng & Chi phí

> **Minh bạch phạm vi đo:** Chỉ số truy xuất chạy trên **corpus thật `837` chunks** (`22` ca kiểm định). Các phép đo streaming, singleflight và tải đồng thời chạy **cục bộ với mô phỏng async xác định** (`Python 3.11.9`, Windows) và **không** được xem là độ trễ Cloud API hay GPU thật.

![Biểu đồ Ablation Truy xuất](docs/diagrams/chart-retrieval-ablation.svg)

![Biểu đồ Streaming & Tải đồng thời](docs/diagrams/chart-streaming-and-stampede.svg)

![Biểu đồ Chi phí Managed LLM API](docs/diagrams/chart-finops-monthly-cost.svg)

Xem đầy đủ bảng số liệu, liên kết JSON gốc và lệnh tái tạo tại **[docs/evaluation.md](docs/evaluation.md)**.

---

## 5. Triển khai Cloud, Khả năng Chịu tải & Cost Engineering

![Hạ tầng Cloud & Khả năng mở rộng](docs/diagrams/06-cloud-infrastructure.svg)

- **Chuẩn hóa Container & IaC (`Dockerfile` + `infra/terraform/main.tf` — *Configured Only*):** Docker multi-stage đóng gói corpus `.jsonl` đã kiểm định và chạy `dataops-audit` ngay lúc build; Terraform cấu hình Cloud Run v2 (`1–2 vCPU`, `1–2 GiB`, `concurrency = 40`, `max_instances = 10`), Direct VPC Egress (`PRIVATE_RANGES_ONLY`) tới Memorystore Redis, IAM tối thiểu quyền và Secret Manager.
- **Capacity Planning theo Định luật Little ($L = \lambda \cdot W$):** Với thời gian phục vụ trung bình ước tính $W_{\text{avg}} \approx 0.389\text{ s}$ (`45%` cache, `10%` OOS, `25%` EASY, `20%` LLM), mức `concurrency = 40` (dự phòng `70%`) cho trần lý thuyết `~72 RPS/replica` *(thực tế bị giới hạn bởi quota RPM/TPM của LLM provider thay vì CPU Cloud Run)*. Tổng kết nối PostgreSQL toàn cụm bị chặn cứng ở `10 instances × 10 conns = 100 kết nối`.
- **Đánh đổi Cold Start vs Warm Instance:** **Economy Cloud** (`min=0, max=4`, `~\$15–\$35/tháng`) tận dụng scale-to-zero tiết kiệm tối đa; **Production Cloud** (`min=1, max=10`, `~\$95–\$380/tháng`) giữ warm instance để tránh cold start.
- **Managed API vs Self-Hosted GPU:** Kiến trúc mặc định sử dụng **Managed LLM API** (không tuyên bố tự triển khai Speculative Decoding hay PagedAttention trên API đóng). Profile `vLLM`/`SGLang` trong `infra/gpu/` chỉ ở trạng thái **Configured Only** cho quy mô `> 3.5 triệu req/tháng` hoặc triển khai nội bộ.

Chi tiết tính toán tải và quy trình xử lý sự cố: **[docs/deployment.md](docs/deployment.md)** · **[docs/operations.md](docs/operations.md)**.

---

## 6. Khởi chạy Nhanh (Quick Start)

```bash
# 1. Cài đặt phụ thuộc backend từ lockfile và cấu hình biến môi trường
uv sync --locked
cp .env.example .env

# 2. Khởi chạy máy chủ FastAPI hợp nhất
uv run traffic-law-qa serve --role unified --host 0.0.0.0 --port 8000

# 3. Khởi chạy giao diện Next.js chính (terminal khác)
cd frontend && npm ci && npm run build
BACKEND_URL=http://127.0.0.1:8000 npm run start
```

Hướng dẫn lint, `mypy`, `pytest` (`>= 80%` coverage), `dataops-audit` và tái tạo sơ đồ: **[docs/development.md](docs/development.md)**.

---

## 7. Tài liệu Chuyên sâu

- **[docs/index.md](docs/index.md)** — Mục lục tổng Diátaxis, quy chuẩn trạng thái & nhật ký hợp nhất
- **[docs/architecture.md](docs/architecture.md)** — Ranh giới Hexagonal, luồng xử lý, bảo mật & Jev escalation
- **[docs/optimization.md](docs/optimization.md)** — Phân tích sâu 11 tư duy tối ưu hệ thống
- **[docs/evaluation.md](docs/evaluation.md)** — Benchmark đã kiểm chứng, JSON gốc & bảng FinOps
- **[docs/deployment.md](docs/deployment.md)** — Capacity Planning Cloud Run, profiles & Terraform
- **[docs/operations.md](docs/operations.md)** — DataOps/MLOps Promotion Gate, giám sát & SRE runbooks
- **[docs/development.md](docs/development.md)** — Cổng chất lượng CI, kiểm định AST & script sinh sơ đồ
- **[docs/diagrams/README.md](docs/diagrams/README.md)** — Bộ 8 sơ đồ kiến trúc SVG + 3 biểu đồ benchmark
- **[docs/decisions/](docs/decisions/)** — Các quyết định kiến trúc (ADR-0001 đến ADR-0006)

---

## 8. Hạn chế & Phạm vi Chưa kiểm chứng

- **Chưa chạy API thật & Cloud thật cục bộ:** Benchmark chất lượng/độ trễ với `DEEPSEEK_API_KEY`, `DASHSCOPE_API_KEY`, `OPENAI_API_KEY` trên tập 100–300 câu hỏi mở rộng, `terraform apply`, tải `k6` trên Cloud Run ↔ Redis VPC thật và benchmark GPU vật lý chưa thực hiện được do thiếu credentials/hạ tầng trả phí cục bộ.
- **Streaming ở chế độ Distributed:** Chế độ `unified` truyền token trực tiếp end-to-end; ở chế độ `distributed`, `HttpLegalAgentAdapter` hiện bọc kết quả JSON `/run` hoàn chỉnh.
- **Semantic Cache mặc định tắt:** Giữ `semantic_enabled = false` cho tới khi kiểm định false-hit trên log truy vấn production thực tế.
