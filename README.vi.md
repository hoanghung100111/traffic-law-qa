# Traffic Law QA

[English](README.md) · [Mục lục Tài liệu](docs/index.md) · [Tư duy Tối ưu Hệ thống](docs/optimization.md) · [Benchmark](docs/evaluation.md)

Trợ lý AI **Pháp luật Giao thông Đường bộ Việt Nam** đối chiếu trực tiếp **Luật 35/2024/QH15**, **Luật 36/2024/QH15** và **Nghị định 168/2024/NĐ-CP** (hiệu lực `01/01/2025`). Thiết kế theo **Strict Hexagonal modular monolith** (`FastAPI` + `Next.js 16` + `Qdrant` + `Redis` + `PostgreSQL` + `Managed LLM APIs`), ưu tiên độ chính xác pháp lý, độ trễ thấp, khả năng chịu tải đồng thời và tối ưu chi phí trên mỗi câu trả lời đúng.

---

## 1. Giá trị Kỹ thuật & Kết quả Đo kiểm

| Trụ cột Kỹ thuật | Kết quả Thực đo / Xác minh | Phạm vi & Trạng thái |
|---|---|---|
| **Truy xuất Căn cứ (`Recall@5` / `Grounding`)** | **`47.73% → 88.64%`** (`+40.91 pts`) / **`73.86% → 97.73%`** | **Corpus thật** (`837` chunks, `22` ca) |
| **Compute Less (Giảm gọi LLM)** | `~70%` truy vấn xử lý không cần LLM (`Cache` + `OOS` + `EASY` trích xuất); bật `Adaptive Thinking` chỉ cho câu `HARD` | **Implemented · Locally Tested** |
| **True Async SSE & Kiểm định Trước khi Phát** | TTFT **`742.76 → 41.59 ms`** (`-94.4%` chưa giữ câu) / **`319.9 ms`** kiểm định trước khi phát; **`0`** mức phạt ảo lọt ra UI | **Mock Benchmark · Locally Tested** |
| **Lossless Streaming Singleflight** | `100` luồng SSE trùng key → **`1` lượt LLM (`-99%`)**; `100` luồng khác key → `302.1 streams/s`; `600` events khớp `100%` từng byte | **Mock Benchmark · Locally Tested** |
| **Chống False-Hit Semantic Cache** | Tỷ lệ trùng sai trên `6` cặp khung phạt hard-negative **`5/6 (83.3%) → 0/6 (0.0%)`** (mặc định tắt `semantic_enabled = false`) | **Locally Tested** |
| **FinOps Managed API (`100k` req/tháng, `30%` LLM)** | **`\$2.78–\$28.80/tháng`** (`Qwen3.7/3.8 Flash` hoặc `DeepSeek V4.1 Flash`) so với `\$106.50/tháng` model flagship | **Cost Model** (`domain/model_registry.py`) |

---

## 2. Kiến trúc Hệ thống

![Tổng quan Kiến trúc Hệ thống](docs/diagrams/01-system-overview.svg)

- **Strict Hexagonal Isolation:** Các tầng `domain/`, `ports/`, `application/` không import bất kỳ thư viện bên thứ ba nào; được kiểm định tự động trong CI bằng AST (cả absolute/relative import) và DFS phát hiện vòng lặp (`tests/unit/test_architecture_invariants.py`).
- **Mặc định Managed API + Serverless Cloud:** Next.js 16 BFF chuyển tiếp raw `ReadableStream` SSE sang dịch vụ FastAPI stateless trên Cloud Run kết nối Qdrant, Memorystore Redis (Direct VPC), PostgreSQL pool có giới hạn và Managed LLM API cô lập (`deepseek/deepseek-flash` chính + `dashscope/qwen3.8-flash` dự phòng).

---

## 3. Các Chiến lược Tối ưu Trọng tâm

![Chuỗi Suy luận Thích ứng](docs/diagrams/02-adaptive-inference-cascade.svg)

- **Compute Less:** Phân tầng 4 mức (`OOS` từ chối cố định, `EASY` trích xuất nguyên văn `Điều`/`Khoản`, `MEDIUM` chạy `thinking.type=disabled`, `HARD` chạy `thinking.type=enabled` và lọc bỏ hoàn toàn `reasoning_content` nội bộ).
- **Compute Once:** Exact Cache 2 tầng L1/L2 gắn namespace SHA-256 của corpus + `AsyncStreamingSingleflight` lossless gắn `seq` tăng dần, tách luồng cô lập khi vượt buffer `512` và dừng an toàn `slow_consumer_overflow` cho client chậm.
- **Retrieve Precisely:** Kết hợp Dense + BM25 qua **DBSF**, tăng điểm khớp cấu trúc `Điều`/`Khoản` và đồ thị tham chiếu trong RAM (`313` liên kết, `< 2 MB`) chỉ chạy Personalized PageRank khi cần suy luận đa bước.
- **Stream Early & Verify Critical Facts:** Native `asyncio` SSE qua `litellm.acompletion(stream=True)` (`0` OS thread/stream) kết hợp kiểm định ranh giới câu trước khi phát delta chứa mức phạt/số điểm.
- **Optimize Cost & Fail Safely:** Hạch toán token thật qua `stream_options.include_usage`, `TokenBudgetTracker` theo TPM, `CircuitBreaker` cô lập endpoint fallback (`api_base = None`) và `Idempotency-Key` chống ghi trùng hội thoại.

Xem phân tích chi tiết (`Problem → Mechanism → Trade-off → Evidence`) tại **[docs/optimization.md](docs/optimization.md)**.

---

## 4. Biểu đồ Benchmark Nổi bật

![Biểu đồ Ablation Truy xuất](docs/diagrams/chart-retrieval-ablation.svg)

![Biểu đồ Streaming & Tải đồng thời](docs/diagrams/chart-streaming-and-stampede.svg)

![Biểu đồ Chi phí Managed LLM API](docs/diagrams/chart-finops-monthly-cost.svg)

Xem phương pháp đo, phạm vi giả lập vs dữ liệu thật và lệnh tái tạo tại **[docs/evaluation.md](docs/evaluation.md)**.

---

## 5. Khởi chạy Nhanh (Quick Start)

```bash
# 1. Cài đặt phụ thuộc backend và cấu hình biến môi trường
uv sync --locked
cp .env.example .env

# 2. Khởi chạy máy chủ FastAPI hợp nhất
uv run traffic-law-qa serve --role unified --host 0.0.0.0 --port 8000

# 3. Khởi chạy giao diện Next.js chính (terminal khác)
cd frontend && npm ci && npm run build
BACKEND_URL=http://127.0.0.1:8000 npm run start
```

Lệnh lint, `mypy`, `pytest` (`>= 80%` coverage), `dataops-audit` và tái tạo sơ đồ nằm tại **[Hướng dẫn Phát triển](docs/development.md)**.

---

## 6. Triển khai Cloud

- **Mô hình mặc định:** Google Cloud Run v2 stateless (`concurrency = 40`, `max_instances = 10`, Direct VPC Egress tới Memorystore Redis, tổng ngân sách tối đa `100` kết nối PostgreSQL toàn cụm), `Dockerfile` đóng gói corpus `.jsonl` đã kiểm định và chạy `dataops-audit` ngay lúc build.
- **Các profile:** Local Dev · Economy Cloud (`min=0`) · Production Cloud (`min=1`) · Self-Hosted GPU tùy chọn (`Configured Only`, không bật trong kiến trúc mặc định).

Xem thêm **[Triển khai & Capacity Planning](docs/deployment.md)** và **[Vận hành & SRE Runbooks](docs/operations.md)**.

---

## 7. Mục lục Tài liệu

- **[docs/index.md](docs/index.md)** — Mục lục tổng & quy chuẩn phân loại trạng thái
- **[docs/architecture.md](docs/architecture.md)** — Ranh giới Hexagonal, luồng xử lý, bảo mật & Jev escalation
- **[docs/optimization.md](docs/optimization.md)** — 11 tư duy tối ưu hệ thống & phân tích đánh đổi
- **[docs/evaluation.md](docs/evaluation.md)** — Kết quả benchmark & bảng chi phí FinOps
- **[docs/deployment.md](docs/deployment.md)** — Mô hình tải Cloud Run (Little's Law) & Terraform profiles
- **[docs/operations.md](docs/operations.md)** — DataOps/MLOps Promotion Gate, giám sát & SRE runbooks
- **[docs/development.md](docs/development.md)** — Cổng chất lượng CI, kiểm định AST & script sinh sơ đồ
- **[docs/diagrams/README.md](docs/diagrams/README.md)** — Bộ 8 sơ đồ kiến trúc SVG + 3 biểu đồ benchmark
- **[docs/decisions/](docs/decisions/)** — Các quyết định kiến trúc (ADR-0001 đến ADR-0006)

---

## 8. Hạn chế & Phạm vi Chưa kiểm chứng

- **Chưa chạy API thật & Cloud thật cục bộ:** Benchmark chất lượng/độ trễ với `DEEPSEEK_API_KEY` / `DASHSCOPE_API_KEY` / `OPENAI_API_KEY` trên tập 100–300 câu hỏi mở rộng, `terraform apply`, tải `k6` qua VPC Cloud Run ↔ Redis thật và benchmark GPU vật lý chưa được chạy do thiếu credentials/hạ tầng trả phí cục bộ.
- **Streaming chế độ Distributed:** Chế độ `unified` truyền token trực tiếp end-to-end; chế độ `distributed` (`HttpLegalAgentAdapter`) hiện bọc kết quả `/run` hoàn chỉnh.
- **Semantic Cache mặc định tắt:** Giữ `semantic_enabled = false` cho tới khi kiểm định false-hit trên log truy vấn production thực tế.
