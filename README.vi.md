# Traffic Law QA

**Nền tảng Hỏi – Đáp Luật Giao thông Đường bộ Việt Nam có Căn cứ Xác thực**
*(Luật 35/2024/QH15 · Luật 36/2024/QH15 · Nghị định 168/2024/NĐ-CP · Hiệu lực từ 01/01/2025)*

**[English](README.md) | [Tiếng Việt](README.vi.md)**

---

## 1. Tổng quan & Bài toán

Câu hỏi pháp lý giao thông đường bộ Việt Nam cực kỳ nhạy cảm với chi tiết định lượng: cùng một hành vi (vượt đèn đỏ, nồng độ cồn, quá tốc độ) nhưng mức phạt và số điểm bị trừ có thể chênh lệch `3x–5x` theo loại phương tiện, khung nồng độ/tốc độ, dung tích xi-lanh và thời điểm áp dụng. Các hệ thống RAG thông thường dễ gặp tình trạng gọi LLM lặp nhiều vòng, SSE buffer toàn bộ câu trả lời trước khi phát, va chạm semantic cache giữa các khung phạt khác nhau và LLM tự bịa con số.

**Traffic Law QA** giải quyết bài toán trên bằng kiến trúc **Hexagonal Modular Monolith** (`FastAPI` + `Next.js` BFF) vận hành trên `837` điều/khoản đã kiểm định (`507` chunk Luật + `330` chunk Nghị định `168/2024/NĐ-CP`, `313` tham chiếu chéo hợp lệ).

---

## 2. Tính năng Chính & Trạng thái Kiểm chứng

| Thành phần | Mô tả kỹ thuật | Trạng thái |
|---|---|---|
| **Thác nước Suy luận 4 Tầng** | Chặn `Out-of-Scope` -> `Easy` trích xuất xác định (`0` LLM call) -> `Medium` tổng hợp 1 bước (`1` LLM call) -> `Hard` tách mệnh đề xác định + chấm điểm `0-LLM` (`1` LLM call) | **Implemented & Locally Validated** |
| **True Unbuffered SSE Streaming (`v1`)** | Truyền token trực tiếp từ LLM (`progress → metadata → delta → done/error`) qua `asyncio.Queue(32)` + Next.js `ReadableStream` proxy + bộ đọc SSE an toàn UTF-8 đa byte + đóng socket upstream ngay khi bấm Dừng | **Implemented & Experimentally Validated** |
| **Truy xuất Lai (`DBSF` + Booster + Selective `PPR`)** | Qdrant `DBSF` (Dense + BM25) -> `StructuralBooster` chuẩn hóa tỷ lệ -> tra cứu trực tiếp `O(1)` cho trích dẫn rõ `Điều+Khoản` hoặc `HippoRAG-2` PPR 6 bước (`<0.4 ms`) | **Implemented & Experimentally Validated** |
| **Bộ Kiểm định Pháp lý Xác định** | Cô lập prompt injection bằng thẻ `<statutory_evidence>`, đặt prefix tĩnh ở byte `0`, hậu kiểm số `Điều`/`Số hiệu`/số tiền phạt VND, tự động cảnh báo hiệu lực `01/01/2025` khi hỏi Nghị định `100/2019/NĐ-CP` | **Implemented & Locally Validated** |
| **Cache 2 Tầng, Singleflight & Chịu lỗi** | L1 LRU + L2 Redis có TTL jitter `±10%`, tự đổi namespace theo mã băm corpus, `SingleflightCoalescer`, `CircuitBreaker`, `BoundedPostgresPool`, Redis sliding-window rate limiter, Admission Bulkhead (`503` + `Retry-After`) | **Implemented & Locally Validated** |
| **Semantic Cache Phân vùng Khung phạt (Opt-in)** | Phân vùng theo `(loại xe, số hiệu, điều, khoản, tiền phạt, trừ điểm, khung cồn, khung tốc độ, phân khối, mốc thời gian, tình tiết tăng nặng)`, **tắt mặc định** (`semantic_enabled = false`) để đảm bảo an toàn pháp lý | **Implemented (Tắt mặc định)** |
| **Frontend Chính (`frontend/`) & Dự phòng (`web/`)** | Next.js BFF + React Legal Research UI (Sáng/Tối, Markdown pháp lý memoized, hộp thoại modal chuẩn accessibility, nút Dừng/Thử lại, chống trùng tin nhắn bằng `Idempotency-Key`). `web/` là bản tĩnh dự phòng phục vụ trực tiếp bởi FastAPI tại `/` | **Implemented & Integration Tested** |
| **Hạ tầng Cloud Run VPC & Hồ sơ GPU Self-Hosted** | Terraform Cloud Run v2 + Direct VPC Egress tới Memorystore Redis (`infra/terraform/main.tf`); cấu hình `vLLM` (`AWQ + FP8 KV`) và `SGLang` (`RadixAttention + tùy chọn EAGLE-3`) trong `infra/gpu/` | **Configured** *(Chưa chạy trên GCP/GPU thật)* |

---

## 3. Tổng quan Kiến trúc

<p align="center">
  <img src="docs/diagrams/hexagonal-architecture.svg" alt="Kiến trúc Hexagonal Traffic Law QA" width="100%"/>
</p>

- **Backend (`src/traffic_law_qa/`):** Cô lập tầng nghiêm ngặt (`domain/`, `ports/`, `application/` không import thư viện ngoài), được kiểm tra tự động cả import tuyệt đối, import tương đối và phát hiện vòng lặp phụ thuộc (DFS cycle check) trong `tests/unit/test_architecture_invariants.py`.
- **Frontend (`frontend/` — Giao diện chính):** Next.js App Router BFF chuyển tiếp `/api/query/stream` không buffer và `/api/chat/*` có xác thực Google OAuth2 Bearer + `Idempotency-Key`.
- **Sơ đồ Diagram-as-Code (`docs/diagrams/d2/`):** Lưu trữ nguồn D2 cho C4 System Context, Hexagonal Architecture, True Streaming Sequence, Retrieval/PPR và Cloud Run Deployment (xem [`docs/diagrams/README.md`](docs/diagrams/README.md)).

---

## 4. Kết quả Benchmark Đã Đo Cục bộ

> **Lưu ý minh bạch:** Ablation truy xuất chạy trên tập văn bản thật `837` điều/khoản (`22` ca kiểm định). Các phép đo streaming & stampede chạy cục bộ trên Python `3.11.9` (Windows) với bộ mô phỏng LLM xác định `240 ms` (`6 tokens × 40 ms`, xem `benchmarks/run_production_benchmark.py`). Kết quả không đại diện cho độ trễ mạng Cloud API hay GPU thật.

| Chỉ số | Baseline | Sau tối ưu | Thay đổi đo được | Phạm vi đo |
|---|---:|---:|---:|---|
| **Truy xuất `Recall@5` / `Grounding`** (`DBSF + Booster + PPR`) | `47.73%` / `73.86%` | **`88.64%` / `97.73%`** | **`+40.91 pts` / `+23.87 pts`** | Corpus thật `837` chunks |
| **Streaming `TTFT`** *(giải mã 240 ms / 6 token)* | `742.76 ms` (`tỷ lệ 0.9999`) | **`43.01 ms`** (`tỷ lệ 0.1743`) | **`-94.21%` TTFT** | Mô phỏng stream cục bộ |
| **Burst 20 request lạnh đồng thời (Singleflight)** | `20` lượt gọi LLM | **`1` lượt gọi (`19` gộp chung)** | **`-95.0%` gọi trùng** | `SingleflightCoalescer` |
| **100 luồng Async SSE** *(trùng key vs khác key, mô phỏng 210 ms + kiểm định trước khi phát)* | `100` lượt LLM / rủi ro lọt số phạt sai | **Trùng key: `1` lượt (`-99%`) · Khác key: `100` lượt (`302.1 streams/s`) · `0` mức phạt ảo** | **Lossless (`600` events) + Pre-flush verified** | `AsyncStreamingSingleflight` + `LegalAnswerVerifier` |
| **False-Hit Semantic Cache (Hard-Negative 6 cặp khung phạt)** | `5 / 6` (`83.33%`) | **`0 / 6` (`0.00%`)** | **Triệt tiêu `100%`** | Bộ test hard-negative |

---

## 5. Khởi chạy Nhanh (Quick Start)

```bash
# 1. Cài đặt phụ thuộc từ lockfile
uv sync --locked
cp .env.example .env

# 2. Kiểm định dữ liệu & chạy trọn bộ cổng chất lượng backend
uv run traffic-law-qa dataops-audit
uv run ruff check . && uv run ruff format --check .
uv run mypy src
uv run pytest --cov=traffic_law_qa --cov-fail-under=80

# 3. Khởi động máy chủ API hợp nhất
uv run traffic-law-qa serve --role unified --host 0.0.0.0 --port 8000

# 4. Build, kiểm thử & chạy giao diện Next.js chính (terminal khác)
cd frontend && npm ci && npm run build && npm run test:integration
BACKEND_URL=http://127.0.0.1:8000 npm run start
```

---

## 6. Tài liệu Chuyên sâu

- **Quyết định Kiến trúc (ADRs) & Sơ đồ:** [`docs/decisions/`](docs/decisions/) (ADR-0001 đến [ADR-0006](docs/decisions/0006-true-streaming-guarded-distributed-cache-and-legal-verifier.md)) · [`docs/diagrams/README.md`](docs/diagrams/README.md)
- **Kiểm toán & Báo cáo Refactor:** [`docs/optimization/system-audit.md`](docs/optimization/system-audit.md) · [`docs/optimization/refactoring-report.md`](docs/optimization/refactoring-report.md) · [`docs/optimization/review-findings.md`](docs/optimization/review-findings.md)
- **Benchmark & FinOps Managed API:** [`docs/optimization/v3-managed-api-and-streaming.md`](docs/optimization/v3-managed-api-and-streaming.md) · [`docs/optimization/v2-capacity-finops-and-gpu.md`](docs/optimization/v2-capacity-finops-and-gpu.md) · [`docs/optimization/bottleneck-analysis-and-benchmarks.md`](docs/optimization/bottleneck-analysis-and-benchmarks.md) · [`docs/optimization/cloud-gpu-cost-and-capacity.md`](docs/optimization/cloud-gpu-cost-and-capacity.md)
- **SRE Runbooks & Hướng dẫn Rollback:** [`docs/optimization/sre-runbooks-and-deployment.md`](docs/optimization/sre-runbooks-and-deployment.md)

---

## 7. Hạn chế Hiện tại & Lộ trình

- **Chưa kiểm chứng trên Cloud & GPU thực tế:** `terraform apply`, kết nối VPC Cloud Run ↔ Memorystore Redis thật, độ trễ API `GEMINI_API_KEY` thật và tốc độ `vLLM`/`SGLang`/`EAGLE-3` trên GPU L4 chưa được chạy do không có tài khoản cloud/GPU trả phí trong môi trường cục bộ.
- **Streaming ở chế độ Distributed:** Chế độ `unified` truyền token trực tiếp end-to-end; ở chế độ `distributed`, `HttpLegalAgentAdapter.stream_complex_query` hiện bọc kết quả `/run` hoàn chỉnh (dự kiến bổ sung `/run/stream` cho kiến trúc phân tán).
- **Kiểm thử E2E Trình duyệt (Playwright):** Hiện đã có integration test Next.js BFF (`node --test`) kiểm chứng streaming, chia gói UTF-8 tiếng Việt, xác thực và `Idempotency-Key`; bộ Playwright đa viewport sẽ được tích hợp thêm trong CI.
- **Con trỏ phân trang (`CursorCodec`):** Mặc định dùng base64 URL-safe JSON có kiểm tra scope/ISO-timezone và hỗ trợ ký `HMAC-SHA256` tùy chọn qua `signing_secret` khi cần chống chỉnh sửa con trỏ.
