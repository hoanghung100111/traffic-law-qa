<div align="center">

# Traffic Law QA — Hệ thống RAG Pháp lý Luật Giao thông Chuẩn Production

**Nền tảng Hỏi – Đáp Luật Giao thông Đường bộ Việt Nam theo Kiến trúc Hexagonal**
*(Luật 35/2024/QH15 · Luật 36/2024/QH15 · Nghị định 168/2024/NĐ-CP)*

**[English](README.md) | [Tiếng Việt](README.vi.md)**

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/Quản_lý_gói-uv-DE5FE9)
![Architecture](https://img.shields.io/badge/Kiến_trúc-Hexagonal_(Ports_%26_Adapters)-0A7EA4)
![Mypy Strict](https://img.shields.io/badge/Mypy-strict_(88_files)-2B5B84)
![Tests](https://img.shields.io/badge/Tests-50_passed_(83.5%25_cov)-2EA44F)
![Cloud](https://img.shields.io/badge/Cloud-GCP_Cloud_Run_%2B_Terraform-4285F4?logo=googlecloud&logoColor=white)

</div>

---

## Mục lục

1. [Tổng quan Hệ thống & Phạm vi Pháp lý](#1-tổng-quan-hệ-thống--phạm-vi-pháp-lý)
2. [Kiến trúc Hệ thống (HLD & Hexagonal LLD)](#2-kiến-trúc-hệ-thống-hld--hexagonal-lld)
3. [Cấu trúc Thư mục & Tách biệt Tài nguyên](#3-cấu-trúc-thư-mục--tách-biệt-tài-nguyên)
4. [Kỹ thuật Tối ưu Độ chính xác RAG & Độ trễ Đuôi](#4-kỹ-thuật-tối-ưu-độ-chính-xác-rag--độ-trễ-đuôi)
5. [Thực nghiệm Benchmark & Bảng Ablation Tái lập được](#5-thực-nghiệm-benchmark--bảng-ablation-tái-lập-được)
6. [Vận hành DataOps, MLOps & AIOps / SRE](#6-vận-hành-dataops-mlops--aiops--sre)
7. [Tài liệu Cấu hình & Biến Môi trường](#7-tài-liệu-cấu-hình--biến-môi-trường)
8. [Đặc tả HTTP API](#8-đặc-tả-http-api)
9. [Sổ tay Lệnh CLI Vận hành](#9-sổ-tay-lệnh-cli-vận-hành)
10. [Cơ chế Bảo mật & Độ tin cậy](#10-cơ-chế-bảo-mật--độ-tin-cậy)
11. [Phát triển Cục bộ, Quality Gate & Triển khai Cloud Production](#11-phát-triển-cục-bộ-quality-gate--triển-khai-cloud-production)
12. [Hồ sơ Quyết định Kiến trúc (ADRs)](#12-hồ-sơ-quyết-định-kiến-trúc-adrs)

---

## 1. Tổng quan Hệ thống & Phạm vi Pháp lý

**Traffic Law QA** là hệ thống backend Hỏi – Đáp (RAG & Agentic QA) chuẩn production cho hệ thống văn bản pháp luật giao thông đường bộ Việt Nam, được thiết kế bài bản theo các tiêu chuẩn kỹ thuật hệ thống lớn:

- **Kiến trúc Hexagonal (Ports & Adapters) nghiêm ngặt:** Tầng `domain/` thuần 100% thư viện chuẩn Python (`0` thư viện ngoài), tách biệt bằng `ports/` (`Protocol`), điều phối qua `application/` Use Cases, cô lập hạ tầng trong `adapters/` (mỗi file một trách nhiệm) và nối tập trung tại một Composition Root duy nhất (`bootstrap.py`). Chiều phụ thuộc được cưỡng chế tự động bằng bài test phân tích AST trong CI.
- **Tách biệt Tài nguyên tuyệt đối khỏi Mã nguồn:** Toàn bộ file cấu hình (`configs/*.toml`, `configs/sql/*.sql`), template prompt (`prompts/`) và dữ liệu văn bản (`data/*.jsonl`, `data/eval_test_cases.json`) nằm hoàn toàn ngoài `src/` và được validate fail-fast ngay lúc khởi động qua Pydantic.
- **Tối ưu Độ chính xác & Độ trễ có cơ sở Khoa học:** Ứng dụng các nguyên lý từ *LegalBench-RAG*, *Anthropic Contextual Retrieval*, *LegalGraphRAG*, *CRAG*, *Adaptive-RAG* và *Speculative/Parallel RAG*: tăng `Hit@1` **12 lần** (`4.55% → 54.55%`), tăng `Recall@5` **`+40.91` điểm %** (`47.73% → 88.64%`), nâng `Grounding Score` lên **`95.45%`**, giảm **`45.6%`** độ trễ `Retrieval p95` và cắt **`44.4%`** số lượt gọi LLM ở Agent đa bước.
- **Vòng đời Ops Khép kín trong 1 Monorepo Mô-đun:**
  - **DataOps:** Tích hợp **Baidu Unlimited-OCR / Unlimited-OCR-2** bóc tách văn bản PDF/ảnh scan nhiều trang (`pypdfium2` + kiểm tra magic bytes), tự động chunk Markdown theo cấu trúc `Chương → Điều → Khoản`, sửa lỗi OCR và kiểm định TFDV (`837/837` chunks, `313/313` tham chiếu chéo hợp lệ).
  - **MLOps:** Cổng thăng cấp đa chỉ số theo *Stanford ARES* & *Google ML Test Score* kèm **Bootstrap 95% CI**, dấu băm SHA-256 provenance và quy trình đổi collection Qdrant xanh/lam không ghi đè.
  - **AIOps / SRE:** Xuất trực tiếp **Prometheus `/metrics`** và **`/ops/diagnostics`** tính tốc độ đốt Error Budget đa cửa sổ (`1h`/`5m`, ngưỡng `14.4x PAGE` / `3.0x TICKET`) theo *Google SRE Workbook Ch. 6*, kèm cây khoanh vùng nguyên nhân gốc kiểu *Microsoft RCACopilot*.

### Phạm vi Cơ sở Dữ liệu Pháp lý (`837` Điều/Khoản đã Kiểm định)
| File Dữ liệu | Văn bản Nguồn | Phân loại (`loai_van_ban`) | Số Chunks | Nội dung Trọng tâm |
|---|---|---|---:|---|
| `data/all_chunks_final.jsonl` | Luật Đường bộ `35/2024/QH15` & Luật TTATGTĐB `36/2024/QH15` | `luat` | `507` | Quy tắc giao thông, nhường đường, độ tuổi/hạng GPLX, niên hạn sử dụng xe |
| `data/nd168_chunks_v5.jsonl` | Nghị định `168/2024/NĐ-CP` (hiệu lực 01/01/2025) | `nghi_dinh` | `330` | Mức phạt tiền (`46.36%` số khoản), trừ điểm/tước GPLX (`dieu_6_khoan_16`, `dieu_7_khoan_13`), `313` tham chiếu chéo |

---

## 2. Kiến trúc Hệ thống (HLD & Hexagonal LLD)

### Sơ đồ Thành phần Mức cao (HLD)

```mermaid
flowchart LR
    Client["Next.js BFF / Web Client"] --> MW["Middleware Bảo mật & Telemetry<br/>(Request-ID, Giới hạn Body, Security Headers, RED)"]
    MW --> HTTP["Driving HTTP Adapters<br/>(/query, /chat/*, /metrics, /ops/diagnostics)"]
    HTTP --> UC["Application Use Cases<br/>(AnswerQuery, RetrieveChunks, RunLegalAgent, ManageChat, IngestLegalDocument)"]
    UC --> DOM["Domain Thuần Stdlib (0 Thư viện Ngoài)<br/>(QueryClassifier, LegalQueryAnalyzer, StructuralBooster, LegalReferenceGraph,<br/>LegalMarkdownChunker, DataQualityAuditor, MlOpsGate, IncidentDiagnostician)"]
    UC --> PORTS["Hợp đồng Ports (Protocols)"]
    PORTS --> QDRANT["Qdrant Hybrid Search & Safe Indexer<br/>(Dense Cosine + BM25 IDF qua RRF)"]
    PORTS --> LLM["LiteLLM & Parallel-Batched LangGraph<br/>(Gemini / OpenAI)"]
    PORTS --> RERANK["Gated Cross-Encoder Reranker<br/>(BAAI/bge-reranker-v2-m3)"]
    PORTS --> OCR["Baidu Unlimited-OCR Adapter<br/>(Qianfan Cloud / vLLM + pypdfium2)"]
    PORTS --> DB["Dual DB Adapter<br/>(Cloud SQL PostgreSQL / Local SQLite)"]
    PORTS --> CACHE["Cache Fail-Open theo Phiên bản<br/>(Redis Memorystore / In-Memory TTL)"]
```

### Luồng Xử lý Request (`POST /query`)

```mermaid
sequenceDiagram
    participant C as Người dùng
    participant MW as Security & Telemetry MW
    participant UC as AnswerQueryUseCase
    participant CACHE as AnswerCachePort
    participant RET as RetrieveChunksUseCase
    participant AG as LangGraphAgentAdapter
    participant TEL as TelemetryAggregator

    C->>MW: POST /query {query}
    MW->>UC: execute(query)
    UC->>CACHE: get(canonical_key)
    alt Trúng Cache (Hit)
        CACHE-->>UC: Câu trả lời đã lưu
    else Trượt Cache (Miss)
        UC->>UC: QueryClassifier (từ khóa -> cosine embedding)
        alt simple_legal
            UC->>RET: Phân tích câu hỏi -> Hybrid RRF -> StructuralBoost -> GatedRerank -> ReferenceGraph
            RET-->>UC: Danh sách điều khoản có căn cứ
        else complex_legal
            UC->>AG: Phân rã -> Truy xuất song song -> Chấm/Viết lại gộp lô JSON -> Tổng hợp
            AG-->>UC: Câu trả lời tổng hợp + Trích dẫn
            Note over UC,AG: Khi LLM lỗi/timeout -> tự động fallback về trích dẫn trực tiếp từ RetrieveChunksUseCase
        end
        UC->>CACHE: put(canonical_key, answer)
    end
    UC->>TEL: record_rag_outcome(class, cache_hit, citations, stage_timings)
    MW->>TEL: record_http_request(status, duration_ms)
    MW-->>C: 200 JSON {answer, citations, latency_ms, stage_timings_ms} + X-Request-Id
```

### Quy tắc Chiều Phụ thuộc Bắt buộc (Kiểm tra tự động bằng AST tại `tests/unit/test_architecture_invariants.py`)

| Tầng | Import Nội bộ Hợp lệ | Thư viện Bên thứ 3 | Trách nhiệm Duy nhất |
|---|---|---|---|
| `domain/` | Chỉ `domain` | **Không (100% Python 3.11 stdlib)** | Thực thể nghiệp vụ, thuật toán chấm điểm, đồ thị tham chiếu, chunker, quy tắc SRE/RCA |
| `ports/` | `domain`, `ports` | **Không (chỉ stdlib)** | Định nghĩa hợp đồng trừu tượng `Protocol` ở ranh giới vào/ra |
| `application/` | `domain`, `ports`, `application` | **Không (chỉ stdlib)** | Điều phối Use Case, đo độ trễ từng chặng, kiểm tra quyền sở hữu |
| `adapters/` | `domain`, `ports`, `adapters` | SDK hạ tầng (`fastapi`, `psycopg`, `qdrant-client`, `litellm`, `fastembed`, `pypdfium2`...) | Triển khai kỹ thuật cụ thể (tuyệt đối không import `application` hay `config`) |
| `bootstrap.py` & `rag_wiring.py` | Toàn bộ tầng | Nhà máy lắp ráp | Composition Root duy nhất hỗ trợ cả chế độ `unified` lẫn `distributed` |
| `cli.py` | `bootstrap`, `operations`, `ablation_runner`, `config` | `uvicorn` | Điểm vào CLI mỏng, chỉ parse tham số |

---

## 3. Cấu trúc Thư mục & Tách biệt Tài nguyên

```text
traffic-law-qa/
├── pyproject.toml                  # Quản lý duy nhất bằng uv: dependency, ruff, mypy strict, pytest-cov
├── uv.lock                         # Khóa chính xác 147 gói thư viện tái lập 100%
├── .python-version                 # Ghim Python 3.11
├── Dockerfile                      # Multi-stage non-root (UID 10001) cài trực tiếp từ uv.lock
├── .env.example                    # Mẫu biến môi trường (0 chứa khóa thật)
├── README.md & README.vi.md        # Tài liệu hệ thống song ngữ Anh – Việt
├── configs/                        # THUẦN TÀI NGUYÊN CẤU HÌNH & SQL DDL (0 file .py)
│   ├── app.toml                    # Server, chế độ triển khai, CORS, rate limit, cache, DB, đường dẫn
│   ├── inference.toml              # LiteLLM generation, giới hạn vòng lặp agent, reranking
│   ├── embedding.toml              # Provider (local_torch | fastembed | litellm | http), batch size
│   ├── retriever.toml              # Hybrid RRF, trọng số structural boost, graph expansion, rerank gate
│   ├── classifier.toml             # Ngưỡng phân loại ý định, câu mẫu prototype, từ khóa
│   ├── legal_lexicon.toml          # Từ điển khẩu ngữ->pháp điển, ánh xạ phương tiện->Điều luật, sửa lỗi OCR
│   ├── ocr.toml                    # Cấu hình Baidu Unlimited-OCR / Unlimited-OCR-2 (Qianfan / vLLM)
│   ├── ops.toml                    # Ngưỡng DataOps, cổng thăng cấp MLOps, chính sách SLO đa cửa sổ
│   ├── eval_gate.json              # Cổng kiểm định chống tụt điểm baseline
│   └── sql/                        # sqlite_chat_schema.sql & postgres_chat_schema.sql
├── prompts/                        # THUẦN TÀI NGUYÊN PROMPT & CÂU TRẢ LỜI MẪU
│   ├── agent/                      # decomposer.txt, grader.txt, rewriter.txt, synthesizer.txt, batch_grader.txt, batch_rewriter.txt
│   ├── ocr_legal_markdown.txt      # Prompt trích xuất Markdown pháp lý có cấu trúc cho Baidu Unlimited-OCR
│   └── responses.toml              # Câu từ chối ngoài phạm vi & miễn trừ thiếu căn cứ pháp lý
├── data/                           # THUẦN DỮ LIỆU VĂN BẢN & BENCHMARK
│   ├── all_chunks_final.jsonl      # 507 điều/khoản Luật 35/2024/QH15 & 36/2024/QH15
│   ├── nd168_chunks_v5.jsonl       # 330 điều/khoản Nghị định 168/2024/NĐ-CP
│   └── eval_test_cases.json        # 24 ca Golden Benchmark chuẩn xác kèm expected_chunk_ids
├── infra/                          # HẠ TẦNG CLOUD PRODUCTION (IaC)
│   ├── cloudbuild.yaml             # Build Docker sau khi pass ruff, mypy, dataops-audit, pytest
│   └── terraform/                  # main.tf (Cloud Run v2, Secret Manager, least-privilege SA) & terraform.tfvars.example
├── docs/decisions/                 # Hồ sơ Quyết định Kiến trúc (ADR-0001 đến ADR-0004)
├── src/traffic_law_qa/             # Gói mã nguồn backend Hexagonal
├── frontend/ & web/                # Giao diện Next.js proxy an toàn & Web client tĩnh
└── tests/                          # Bộ test Unit, AST Architecture, Bảo mật/IDOR, Integration (50 tests)
```

---

## 4. Kỹ thuật Tối ưu Độ chính xác RAG & Độ trễ Đuôi

Từ việc phân tích thực tế 837 chunks văn bản luật, hệ thống giải quyết triệt để 4 điểm nghẽn cốt lõi dựa trên các nghiên cứu đầu ngành (chi tiết tại [ADR-0003](docs/decisions/0003-accuracy-and-latency-optimizations.md)):

1. **Lệch Từ vựng Khẩu ngữ vs. Pháp điển (*Anthropic Contextual Retrieval*, 2024):**
   - `LegalQueryAnalyzer` tự động mở rộng khẩu ngữ (*"vượt đèn đỏ"*, *"kẹp 3"*, *"bằng lái"*, *"không gương"*) sang thuật ngữ văn bản luật (*"không chấp hành hiệu lệnh của đèn tín hiệu giao thông"*, *"chở theo từ 03 người trở lên"*, *"giấy phép lái xe"*) đọc từ `configs/legal_lexicon.toml`.
   - Câu hỏi có ý định hỏi mức phạt/trừ điểm được định tuyến thẳng vào `LegalSource.NGHI_DINH`, triệt tiêu việc phải truy vấn Qdrant hai lần và cắt giảm **`45.6%`** độ trễ `Retrieval p95`.
2. **Nhiễu chéo Phương tiện & Bẫy Chuỗi con BM25:**
   - Điều `6/13` (ô tô), Điều `7/14` (xe máy) và Điều `8/16/19` (*"xe máy chuyên dùng"* — chứa đúng chuỗi con *"xe máy"*) có tới ~90% câu chữ mô tả lỗi giống nhau.
   - `StructuralBooster` chuẩn hóa theo tỷ lệ (`score / max_score`) kết hợp thưởng/phạt cấu trúc theo đúng nhóm phương tiện, khớp cứng `Điều`/`Khoản`/`Số hiệu`, ưu tiên khoản có trường mức phạt tiền và khớp chuyên biệt Điều `18` cho lỗi không có GPLX.
3. **Đứt gãy giữa "Khoản Phạt tiền" và "Khoản Trừ điểm GPLX" (*LegalGraphRAG*):**
   - Trong Nghị định `168/2024/NĐ-CP`, mức phạt tiền nằm ở Khoản `1–11` còn mức trừ điểm GPLX nằm ở cuối Điều (`dieu_6_khoan_16`, `dieu_7_khoan_13`).
   - `LegalReferenceGraph` kết hợp `InMemoryCorpusLookupAdapter` ($O(1)$ RAM) tự động nối hai chiều khoản phạt tiền với khoản trừ điểm tương ứng và ghép lại các mảnh cắt dài `_p1/_p2` mà không cần dựng thêm Graph DB nặng nề.
4. **Cắt giảm Độ trễ Đuôi & Chi phí Token (*CRAG*, *Adaptive-RAG*, *Speculative/Parallel RAG*):**
   - **Gated Reranking (`GatedRerankerAdapter`):** Tự động bỏ qua Cross-Encoder nặng khi ứng viên top-1 vượt trội rõ rệt (`margin >= 0.25`).
   - **Agent Song song & Gộp lô (`LangGraphAgentAdapter`):** Truy xuất đồng thời các câu hỏi con qua `ThreadPoolExecutor` và gom toàn bộ bước chấm điểm/viết lại thành **1 lượt prompt JSON duy nhất** (`batch_grader.txt`, `batch_rewriter.txt`).
   - **Chuẩn hóa Khóa Cache:** Chuẩn hóa Unicode NFC + chữ thường + bỏ dấu câu giúp tăng tỷ lệ trúng cache an toàn mà không gây sai lệch ngữ nghĩa.

---

## 5. Thực nghiệm Benchmark & Bảng Ablation Tái lập được

> Mọi con số dưới đây đều là **kết quả đo đạc thực tế** chạy trực tiếp trên kho mã nguồn này, kèm câu lệnh tái lập đầy đủ.

### 5.1. Bảng Ablation 4 Tầng trên Toàn bộ `837` Chunks Pháp luật Thật

- **Lệnh tái lập:** `uv run traffic-law-qa ablation`
- **Điều kiện đo:** Toàn bộ `837` chunks index trong Qdrant (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` ONNX + `Qdrant/bm25` Hybrid RRF), đánh giá trên `22` ca pháp lý chuẩn (`top_k = 5`, Nghị định `168/2024/NĐ-CP` + Luật `35, 36/2024/QH15`).

| Cấp độ Pipeline RAG | Hit@1 | Recall@5 | MRR@5 | nDCG@5 | Grounding Score | Retrieval p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **0. Baseline Hybrid RRF** *(Dense + BM25 thuần)* | `4.55%` | `47.73%` | `0.2076` | `0.2731` | `73.86%` | `189.00` |
| **1. + Mở rộng Truy vấn & Định tuyến Phạt** | `4.55%` | `68.18%` | `0.3447` | `0.4237` | `88.64%` | `102.93` |
| **2. + Structural Booster (Phương tiện & Điều/Khoản)** | **`54.55%`** | **`88.64%`** | **`0.6985`** | **`0.7301`** | **`95.45%`** | `108.77` |
| **3. + Đồ thị Tham chiếu Hai chiều (`dieu_7_k13` / `dieu_6_k16`)** | **`54.55%`** | **`88.64%`** | **`0.6985`** | **`0.7301`** | **`95.45%`** | **`102.82`** |
| **Mức Cải thiện Ròng (Tầng 3 so với Baseline)** | **`+50.00 đ% (12x)`** | **`+40.91 đ%`** | **`+0.4909 (3.36x)`** | **`+0.4570 (2.67x)`** | **`+21.59 đ%`** | **`-45.60%`** |

### 5.2. Bảng Ablation Độ trễ & Số lượt Gọi LLM của Agent Đa bước

- **Điều kiện đo:** `3` câu hỏi con kèm `1` vòng viết lại CRAG (`2` câu con không đạt ở lượt 1 được viết lại và truy xuất lại), chạy trên truy xuất Qdrant thật kết hợp RTT giả lập `250 ms`/lượt gọi LLM.

| Kiến trúc Agent | Số lượt gọi LLM / Query | Tổng Độ trễ (ms) | Mức Tiết kiệm |
|---|---:|---:|---|
| **Vòng lặp LangGraph Tuần tự Cũ** | `9` | `2,582.33` | Baseline |
| **Truy xuất Song song + Gộp lô JSON 1 lượt** | **`5`** | **`1,574.06`** | **`-44.44%` lượt gọi LLM · `-39.04%` độ trễ** |

### 5.3. Benchmark Độ trễ HTTP Thực tế trên Uvicorn

- **Điều kiện đo:** `30` requests, `concurrency = 5`, tắt cache, chạy trực tiếp qua TCP/HTTP trên Uvicorn với cổng AI/vector xác định in-memory trên dữ liệu thật (đo overhead của toàn bộ tầng HTTP + Middleware + Hexagonal, *không* đại diện cho độ trễ mạng Cloud LLM):
  - **Tỷ lệ thành công:** `30/30` (`0` lỗi) trong `0.307 s`
  - **Độ trễ HTTP:** `p50 = 29.73 ms`, `p95 = 140.33 ms`, `p99 = 145.09 ms`

---

## 6. Vận hành DataOps, MLOps & AIOps / SRE

Thiết kế dựa trên **Google ML Test Score** (*Breck et al.*), **Google TFDV**, **Stanford ARES** (*NAACL 2024*), **Google SRE Workbook Ch. 6** và **Microsoft RCACopilot** (*EuroSys*) — xem chi tiết tại [ADR-0004](docs/decisions/0004-dataops-mlops-aiops-observability.md).

### 6.1. DataOps (OCR đầu vào, Làm sạch & Kiểm định Corpus)
- **Đường ống Baidu Unlimited-OCR / Unlimited-OCR-2 (`traffic-law-qa ocr-ingest`):**
  - `DocumentPageLoaderAdapter` xác thực **magic bytes nhị phân thật** (`%PDF-`, PNG, JPEG, WEBP) và giới hạn dung lượng trước khi cắt trang PDF bằng `pypdfium2`.
  - `BaiduUnlimitedOcrAdapter` gọi chuẩn OpenAI-compatible tới Baidu Qianfan Cloud (`unlimited-ocr-2`) hoặc server `vLLM/SGLang` tự host (`baidu/Unlimited-OCR`).
  - `LegalMarkdownChunker` tự động tách phân cấp `Chương`, `Mục`, `Điều`, `Khoản`, bắt mức phạt (`muc_phat_tu`/`muc_phat_den`) và tham chiếu chéo (`referenced_dieu`) xuất thẳng ra `.jsonl`.
- **Kiểm định Corpus Tự động (`traffic-law-qa dataops-audit`, khóa cứng trong CI & Cloud Build):**
  - Tự động sửa lỗi OCR hệ thống từ `configs/legal_lexicon.toml [ocr_normalizations]` và kiểm tra số lượng, độ phủ mức phạt, độ dài văn bản và tham chiếu chéo.
  - **Kết quả Kiểm định Hiện tại:** `passed: true` · `837` chunks (`507` Luật, `330` Nghị định) · độ phủ mức phạt `46.36%` · **`313/313` tham chiếu hợp lệ (`0` lỗi đứt gãy)** · `0` bất thường độ dài.

### 6.2. MLOps (Cổng Thăng cấp Đa chỉ số)
- **Lệnh thực thi:** `uv run traffic-law-qa mlops-gate [--report ablation.json]`
- Kiểm định đồng thời ngưỡng trong `configs/ops.toml [mlops_gate]` (`Recall@5 >= 0.80`, `MRR@5 >= 0.60`, `nDCG@5 >= 0.65`, `Grounding >= 0.88`, `Retrieval p95 <= 500 ms`), tính **Bootstrap 95% Confidence Interval**, gắn mã băm SHA-256 của dữ liệu & cấu hình và chấm đủ **4 trụ cột Google ML Test Score** (`4/4`) trước khi cấp quyền `PROMOTE`.
- Quy trình index xanh/lam an toàn: `QdrantIndexWriterAdapter` cấm `--recreate` và từ chối ghi đè collection đã tồn tại.

### 6.3. AIOps & SRE Observability
- **`GET /metrics`:** Xuất trực tiếp chuẩn Prometheus gồm `traffic_law_qa_http_requests_total`, `traffic_law_qa_http_errors_total`, `traffic_law_qa_rate_limited_total`, `traffic_law_qa_availability_burn_rate{window="long|short"}`, `traffic_law_qa_latency_ms{quantile="0.5|0.95|0.99"}` và `traffic_law_qa_rag_zero_citation_ratio`.
- **`GET /ops/diagnostics`:** Tính **Google SRE Multi-Window Error Budget Burn Rate** (cửa sổ dài `1h` / cửa sổ ngắn `5m` theo tỷ lệ `1:12`; `14.4x` báo `PAGE`, `3.0x` báo `TICKET`) và chạy cây quyết định khoanh vùng lỗi gốc kiểu *RCACopilot* (`UPSTREAM_LLM_DEGRADATION`, `VECTOR_STORE_LATENCY_OR_OUTAGE`, `RETRIEVAL_CORPUS_DRIFT`, `TRAFFIC_ABUSE_SPIKE`) kèm các bước Runbook an toàn, ẩn 100% dữ liệu người dùng.

---

## 7. Tài liệu Cấu hình & Biến Môi trường

Mọi tham số nằm trong `configs/*.toml` và có thể ghi đè qua biến môi trường (`.env.example`), được validate fail-fast lúc khởi động:

| Phân hệ | File Cấu hình | Biến Môi trường Chính | Mục tiêu Production Cloud |
|---|---|---|---|
| **Server & Triển khai** | `configs/app.toml` | `DEPLOYMENT_MODE` (`unified` \| `distributed`), `HOST`, `PORT` | 1 container Cloud Run hợp nhất hoặc 4 microservices |
| **Sinh Văn bản LLM** | `configs/inference.toml` | `LITELLM_MODEL`, `GEMINI_API_KEY`, `OPENAI_API_KEY` | LiteLLM (`gemini/gemini-2.0-flash-lite`, `temp=0.0`, `timeout=30s`) |
| **Dense Embeddings** | `configs/embedding.toml` | `EMBEDDING_PROVIDER` (`fastembed` \| `litellm` \| `local_torch` \| `http`), `EMBEDDING_MODEL_NAME` | ONNX CPU (`FastEmbed`), Cloud API (`LiteLLM`) hoặc `AITeamVN/Vietnamese_Embedding` |
| **Hybrid RAG & Boost** | `configs/retriever.toml`, `configs/legal_lexicon.toml` | `QDRANT_URL`, `QDRANT_KEY`, `QDRANT_COLLECTION`, `SPARSE_MODEL_NAME` | Qdrant Cloud (`Dense Cosine + BM25 IDF` qua `RRF`) + Reference Graph |
| **Reranker** | `configs/inference.toml`, `configs/retriever.toml` | `RERANKING_ENABLED`, `RERANKER_MODEL_NAME` | `BAAI/bge-reranker-v2-m3` có cổng thoát sớm (`fast_exit_margin=0.25`) |
| **OCR Tài liệu** | `configs/ocr.toml` | `BAIDU_OCR_ENDPOINT_URL`, `BAIDU_OCR_MODEL`, `BAIDU_OCR_API_KEY` | Baidu **Unlimited-OCR-2** (Qianfan Cloud) hoặc `vLLM/SGLang` tự host |
| **Cơ sở dữ liệu Chat** | `configs/app.toml` | `DB_BACKEND` (`postgres` \| `sqlite`), `DATABASE_URL`, `CHAT_DB_PATH` | Cloud SQL / Neon / Supabase PostgreSQL (`psycopg` v3) |
| **Cache Câu trả lời** | `configs/app.toml` | `CACHE_BACKEND` (`redis` \| `memory` \| `disabled`), `REDIS_URL`, `CACHE_VERSION` | Memorystore Redis hoặc cache RAM có TTL (fail-open) |
| **Chính sách Ops & SLO** | `configs/ops.toml` | Cấu hình qua TOML (`[dataops]`, `[mlops_gate]`, `[slo]`) | Cổng DataOps/MLOps trong CI/CD & cảnh báo SRE Burn-Rate |
| **Bảo mật & Xác thực** | `configs/app.toml` | `GOOGLE_CLIENT_ID`, `INTERNAL_AUTH_MODE` (`google` \| `none`), `RATE_LIMIT_ENABLED` | Google OAuth2 ID Token + Cloud Run IAM OIDC + Rate Limiter |

---

## 8. Đặc tả HTTP API

| Method & Đường dẫn | Xác thực | Mô tả Chức năng |
|---|---|---|
| `GET /health` | Công khai | Liveness probe (`{"status": "ok"}`) |
| `GET /ready` | Công khai | Readiness probe (`{"status": "ready"}`) |
| `GET /metrics` | Vận hành | Xuất metric chuẩn Prometheus (`text/plain; version=0.0.4`) |
| `GET /ops/diagnostics` | Vận hành | Chẩn đoán SRE Multi-Burn-Rate & RCACopilot dạng JSON |
| `POST /query` | Công khai (Có Rate Limit) | Hỏi – đáp luật giao thông trả về `answer`, `query_class`, `cache_hit`, `citations`, `latency_ms`, `stage_timings_ms` |
| `GET /chat/sessions` & `/chat/sessions/page` | Google OAuth2 Bearer | Liệt kê / phân trang keyset các phiên chat của chính người dùng (`Cache-Control: no-store`) |
| `POST /chat/sessions` | Google OAuth2 Bearer | Tạo phiên trò chuyện mới (`201 Created`) |
| `PATCH /chat/sessions/{id}` · `DELETE /chat/sessions/{id}` | Google OAuth2 Bearer | Đổi tên hoặc xóa phiên chat (trả `404` khi truy cập trái phép IDOR) |
| `GET /chat/sessions/{id}/messages` & `/page` | Google OAuth2 Bearer | Lấy / phân trang lịch sử tin nhắn theo thứ tự thời gian |
| `POST /chat/sessions/{id}/messages` | Google OAuth2 Bearer (Có Rate Limit) | Trả lời câu hỏi mới và lưu nguyên tử cặp hỏi–đáp vào DB |
| `POST /encode` · `/retrieve` · `/run` | IAM Nội bộ | Endpoint nội bộ khi chạy ở chế độ `distributed` |

**Ví dụ Phản hồi `POST /query`:**
```json
{
  "query": "vượt đèn đỏ xe máy bị phạt bao nhiêu",
  "answer": "• Điều 7 Khoản 7 — 168/2024/NĐ-CP: phạt từ 4,000,000 đến 6,000,000 VND\n  ...",
  "query_class": "simple_legal",
  "cache_hit": false,
  "citations": ["Điều 7 Khoản 7 — 168/2024/NĐ-CP"],
  "latency_ms": 102.82,
  "stage_timings_ms": {
    "cache_ms": 0.18,
    "classify_ms": 0.06,
    "retrieve_ms": 102.51,
    "generate_ms": 0.0,
    "total_ms": 102.82
  }
}
```

---

## 9. Sổ tay Lệnh CLI Vận hành

Toàn bộ luồng vận hành chạy thống nhất qua `uv run traffic-law-qa <lệnh>`:

```bash
# Khởi chạy HTTP Server (chế độ unified hợp nhất hoặc phân tách theo role)
uv run traffic-law-qa serve --role unified --host 0.0.0.0 --port 8000

# DataOps: Chuyển đổi PDF/ảnh scan văn bản luật qua Baidu Unlimited-OCR sang JSONL chuẩn
uv run traffic-law-qa ocr-ingest scan_nd168.pdf \
  --so-hieu "168/2024/NĐ-CP" \
  --ten-van-ban "NGHỊ ĐỊNH 168/2024/NĐ-CP" \
  --loai-van-ban nghi_dinh \
  --output data/ingested_nd168.jsonl

# DataOps: Kiểm định toàn vẹn dữ liệu, sửa OCR và kiểm tra tham chiếu chéo
uv run traffic-law-qa dataops-audit

# DataOps: Xuất bảng băm SHA-256 provenance của corpus và cấu hình embedding
uv run traffic-law-qa manifest

# DataOps: Kiểm tra corpus hoặc nạp index lên collection Qdrant mới (cấm --recreate)
uv run traffic-law-qa index --validate-only
QDRANT_COLLECTION=traffic_law_vn_v1 uv run traffic-law-qa index

# MLOps: Chạy thực nghiệm Ablation 4 tầng & cổng thăng cấp đa chỉ số
uv run traffic-law-qa ablation
uv run traffic-law-qa mlops-gate

# Đo độ trễ & Đánh giá Gateway đang chạy
uv run traffic-law-qa latency --url http://127.0.0.1:8000/query --count 30 --concurrency 5
uv run traffic-law-qa eval --gateway-url http://127.0.0.1:8000 --output data/eval_results.json
uv run traffic-law-qa check-gate data/eval_results.json data/baseline_results.json
```

---

## 10. Cơ chế Bảo mật & Độ tin cậy

- **Không Hardcode Bí mật:** Toàn bộ khóa API/DSN nằm ở `.env` (local) hoặc **Google Secret Manager** (Cloud Run); `.env*` và `*.tfvars` bị chặn tuyệt đối ở cả `.gitignore` lẫn `.dockerignore`.
- **Phân quyền Cấp Đối tượng (Chống IDOR / BOLA):** Mọi câu SQL đọc/sửa/xóa trong `PostgresChatRepository` và `SqliteChatRepository` đều ràng buộc `(id, user_id)` trích từ Google OAuth2 ID Token đã xác thực, trả `404` khi người khác đoán ID phiên.
- **Bảo vệ Đầu vào & Tệp Tải lên:** Schema Pydantic `extra="forbid"` chặn Mass Assignment (`422`), giới hạn JSON body `16 KiB` (`413`), và `DocumentPageLoaderAdapter` kiểm tra trực tiếp magic bytes nhị phân (`%PDF-`, PNG, JPEG, WEBP) thay vì tin vào đuôi file.
- **Chống Lạm dụng & Security Headers:** Sliding-window rate limiting theo IP/User (`429` + `Retry-After`), `Cache-Control: no-store` trên `/chat/*` và `/ops/*`, đầy đủ `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, `CSP`, ẩn hoàn toàn stack trace trong lỗi trả về, và chạy Docker bằng non-root user (`UID 10001`).
- **Chống Ảo giác Pháp lý (Anti-Hallucination):** Khi không có điều khoản truy xuất đạt chuẩn, hệ thống trả câu từ chối chuẩn từ resource mà không gọi LLM sinh chữ; khi LLM gặp sự cố, hệ thống tự động hạ cấp an toàn về trích dẫn trực tiếp điều khoản từ Qdrant.

---

## 11. Phát triển Cục bộ, Quality Gate & Triển khai Cloud Production

### Cài đặt Cục bộ & Chạy Quality Gate Tự động
```bash
# 1. Đồng bộ chính xác môi trường đã khóa
uv sync --locked

# 2. Chạy toàn bộ Quality Gate Backend (giống hệt .github/workflows/ci.yml)
uv lock --check
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run traffic-law-qa dataops-audit
uv run pytest --cov=traffic_law_qa --cov-fail-under=80

# 3. Chạy Quality Gate Frontend Next.js
cd frontend && npm ci && npm run test:integration && npm run build
```

### Triển khai Google Cloud Run Production (Terraform + Secret Manager)
1. **Build & Kiểm định Image Bất biến:** Chạy `infra/cloudbuild.yaml` trên Cloud Build (tự động kiểm tra `ruff`, `mypy`, `dataops-audit`, `pytest --cov` trước khi đẩy image lên Artifact Registry).
2. **Nạp Khóa vào Google Secret Manager:** Tạo các secret `traffic-law-gemini-api-key`, `traffic-law-qdrant-api-key` và `traffic-law-database-url`.
3. **Cấu hình & Triển khai Terraform (`infra/terraform/main.tf`):**
   ```bash
   cp infra/terraform/terraform.tfvars.example infra/terraform/terraform.tfvars
   # Điền project_id, image_digest (sha256:...), qdrant_url, google_client_id
   cd infra/terraform
   terraform init
   terraform plan -out=tfplan
   terraform apply tfplan
   ```

---

## 12. Hồ sơ Quyết định Kiến trúc (ADRs)

- [ADR-0001: Kiến trúc Mô-đun Hexagonal Ports-and-Adapters](docs/decisions/0001-hexagonal-modular-architecture.md)
- [ADR-0002: Chiến lược Cloud Inference, Hybrid RAG, Reranking & Dual-Database](docs/decisions/0002-cloud-inference-rag-and-storage.md)
- [ADR-0003: Tối ưu Độ chính xác RAG & Độ trễ Đuôi theo Nghiên cứu Khoa học](docs/decisions/0003-accuracy-and-latency-optimizations.md)
- [ADR-0004: DataOps, Cổng Thăng cấp MLOps & Giám sát SRE/AIOps chuẩn Big Tech](docs/decisions/0004-dataops-mlops-aiops-observability.md)
