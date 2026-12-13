<div align="center">

# Traffic Law QA — Hệ thống RAG Pháp lý Chuẩn Production & Tối ưu Độ trễ Inference

**Nền tảng Hỏi – Đáp Luật Giao thông Đường bộ Việt Nam theo Kiến trúc Hexagonal**
*(Luật 35/2024/QH15 · Luật 36/2024/QH15 · Nghị định 168/2024/NĐ-CP)*

**[English](README.md) | [Tiếng Việt](README.vi.md)**

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/Quản_lý_gói-uv-DE5FE9)
![Architecture](https://img.shields.io/badge/Kiến_trúc-Hexagonal_(Ports_%26_Adapters)-0A7EA4)
![Mypy Strict](https://img.shields.io/badge/Mypy-strict_(103_files)-2B5B84)
![Tests](https://img.shields.io/badge/Tests-71_passed_(>80%25_cov)-2EA44F)
![Diagrams](https://img.shields.io/badge/Diagrams-cathrynlavery%2Fdiagram--design-BF4520)
![Cloud](https://img.shields.io/badge/Cloud-GCP_Cloud_Run_%2B_Terraform-4285F4?logo=googlecloud&logoColor=white)

</div>

---

## Mục lục

1. [Tổng quan Hệ thống & Phạm vi Pháp lý](#1-tổng-quan-hệ-thống--phạm-vi-pháp-lý)
2. [Kiến trúc Hệ thống Chuẩn Biên tập (`diagram-design`)](#2-kiến-trúc-hệ-thống-chuẩn-biên-tập-diagram-design)
3. [Kỹ thuật Tối ưu Độ trễ Inference & Cắt giảm Số lượt gọi LLM](#3-kỹ-thuật-tối-ưu-độ-trễ-inference--cắt-giảm-số-lượt-gọi-llm)
4. [Thuật toán Truy xuất Thế hệ mới (`DBSF` + `HippoRAG-2 PPR`)](#4-thuật-toán-truy-xuất-thế-hệ-mới-dbsf--hipporag-2-ppr)
5. [Thực nghiệm Benchmark & Bảng Ablation Tái lập được](#5-thực-nghiệm-benchmark--bảng-ablation-tái-lập-được)
6. [DataOps Tự động, Versioning MLOps Zero-Downtime & Giám sát Drift AIOps](#6-dataops-tự-động-versioning-mlops-zero-downtime--giám-sát-drift-aiops)
7. [Cấu trúc Thư mục & Tách biệt Tài nguyên](#7-cấu-trúc-thư-mục--tách-biệt-tài-nguyên)
8. [Tài liệu Cấu hình & Biến Môi trường](#8-tài-liệu-cấu-hình--biến-môi-trường)
9. [Đặc tả HTTP & SSE Streaming API](#9-đặc-tả-http--sse-streaming-api)
10. [Sổ tay Lệnh CLI Vận hành](#10-sổ-tay-lệnh-cli-vận-hành)
11. [Bảo mật, Quality Gate & Triển khai Cloud Production](#11-bảo-mật-quality-gate--triển-khai-cloud-production)
12. [Hồ sơ Quyết định Kiến trúc (ADRs) & Nền tảng Big Tech Papers](#12-hồ-sơ-quyết-định-kiến-trúc-adrs--nền-tảng-big-tech-papers)

---

## 1. Tổng quan Hệ thống & Phạm vi Pháp lý

**Traffic Law QA** là nền tảng backend RAG & Agentic QA chuẩn production chuyên biệt cho hệ thống pháp luật giao thông đường bộ Việt Nam, kết hợp chặt chẽ kiến trúc phần mềm sạch với các thuật toán tối ưu Inference và MLOps từ các bài báo khoa học Big Tech:

- **Kiến trúc Hexagonal (Ports & Adapters) nghiêm ngặt:** Tầng `domain/` thuần 100% thư viện chuẩn Python (`0` phụ thuộc ngoài), giao tiếp qua `ports/` (`Protocol`), điều phối tại `application/`, cô lập hạ tầng ở `adapters/` (`<= 320` dòng/file) và lắp ráp duy nhất tại `bootstrap.py`, được kiểm chứng tự động bằng AST test trong CI.
- **Thác nước Suy luận 4 Tầng Tối ưu Độ trễ (4-Tier Inference Cascade):** Kết hợp **L1 Exact Redis Cache**, **L2 Guarded Semantic Cache (phân vùng thực thể pháp lý)**, **Bộ định tuyến Split Conformal + Hybrid Jev Escalation**, **Tổng hợp 1-bước cho câu hỏi `Medium` (`1` lần gọi LLM)** và **Agent Tách mệnh đề xác định + Chấm điểm `0-LLM` (`1` lần gọi LLM)** — cắt giảm tới **`88.89%` số lượt gọi LLM** (`9 → 1` call) cho câu hỏi đa vi phạm phức tạp, đồng thời triệt tiêu hoàn toàn việc nhúng vector kép nhờ `MemoizedDenseEmbeddingAdapter`.
- **Thuật toán Truy xuất Pháp lý Thế hệ mới:** Kết hợp **Distribution-Based Score Fusion (`DBSF`, chuẩn hóa $\mu \pm 3\sigma$)** và lượng tử hóa **`INT8` / Binary trong RAM** của Qdrant với **Structural Metadata Booster** và thuật toán **Personalized PageRank (`HippoRAG 2`)** chạy `<0.4 ms` trên ma trận thưa `837` điều khoản.
- **Vòng đời Khép kín DataOps – MLOps – AIOps:**
  - **DataOps:** Số hóa PDF/ảnh scan qua **Baidu Unlimited-OCR-2 / vLLM**, tách phân cấp `Chương → Điều → Khoản`, khử lỗi OCR tiếng Việt và kiểm định TFDV (`837/837` chunks, `313/313` tham chiếu chéo hợp lệ).
  - **MLOps:** Tính khoảng tin cậy **Bootstrap 95% CI trên phân phối điểm thật từng ca test**, kiểm định ý nghĩa thống kê **Paired Bootstrap ($p$-value)** khi so sánh ma trận `(Embedding × LLM)`, cô lập collection theo mã băm phiên bản và hoán đổi **Qdrant Alias (`switch-alias`)** với `0 ms` downtime.
  - **AIOps / SRE:** Xuất trực tiếp **Prometheus `/metrics`** và **`/ops/diagnostics`** theo *Google SRE Multi-Burn-Rate SLO* (`1h`/`5m`) cùng cây chẩn đoán sự cố tự động kiểu *Microsoft RCACopilot*.

### Phạm vi Cơ sở Dữ liệu Pháp lý (`837` Điều/Khoản đã Kiểm định)
| File Dữ liệu | Văn bản Nguồn | Phân loại (`loai_van_ban`) | Số Chunks | Nội dung Trọng tâm |
|---|---|---|---:|---|
| `data/all_chunks_final.jsonl` | Luật Đường bộ `35/2024/QH15` & Luật TTATGTĐB `36/2024/QH15` | `luat` | `507` | Quy tắc giao thông, nhường đường, độ tuổi/hạng GPLX, niên hạn phương tiện |
| `data/nd168_chunks_v5.jsonl` | Nghị định `168/2024/NĐ-CP` (hiệu lực 01/01/2025) | `nghi_dinh` | `330` | Khung phạt tiền (`46.36%` số khoản), trừ điểm GPLX (`dieu_6_khoan_16`, `dieu_7_khoan_13`), `313` tham chiếu chéo |

---

## 2. Kiến trúc Hệ thống Chuẩn Biên tập (`diagram-design`)

Toàn bộ hệ thống sơ đồ kiến trúc tại `docs/diagrams/` được thiết kế và kiểm định tự động bằng hệ thống thiết kế **[`cathrynlavery/diagram-design`](https://github.com/cathrynlavery/diagram-design)** (vượt qua cả `self_check.py` lẫn `verify_geometry.py` với `0` lỗi chồng lấp nhãn/đường nối, xuất trực tiếp ra SVG độc lập chuẩn XML qua `export_svg.py`):
- **Ngôn ngữ Thị giác Tối giản & Có Trọng tâm:** Nền giấy trắng khói (`#f5f5f5`), chữ mực đen (`#2d3142`), đường dẫn trực giao (`#4f5d75`), và chỉ dùng duy nhất màu điểm nhấn cam đất (`#bf4520`) cho `1–2` nút điều phối trọng yếu nhất mỗi sơ đồ.
- **Zero-JS Overhead:** Tệp gốc HTML (`docs/diagrams/*.html`) đi kèm tệp vector độc lập (`docs/diagrams/*.svg`) hiển thị sắc nét trên mọi trình duyệt và GitHub mà không tốn tài nguyên thực thi.

### 2.1. Sơ đồ Thành phần Hexagonal & Luồng Đơn Nhúng (Single-Embed Topology)

<p align="center">
  <img src="docs/diagrams/hexagonal-architecture.svg" alt="Kiến trúc Hexagonal RAG Pháp lý" width="100%"/>
</p>

### 2.2. Quy tắc Cô lập Tầng (Cưỡng chế tự động bằng AST tại `tests/unit/test_architecture_invariants.py`)

| Tầng | Import Nội bộ Hợp lệ | Thư viện Bên thứ 3 | Trách nhiệm Duy nhất |
|---|---|---|---|
| `domain/` | Chỉ `domain` | **Không (100% Python 3.11 stdlib)** | Thực thể, Conformal Calibrator, Guarded Semantic Cache, PPR Graph, Booster, Paired Bootstrap MLOps |
| `ports/` | `domain`, `ports` | **Không (chỉ stdlib)** | Hợp đồng trừu tượng `Protocol` ở ranh giới vào/ra |
| `application/` | `domain`, `ports`, `application` | **Không (chỉ stdlib)** | Điều phối thác nước 4 tầng, đo độ trễ từng chặng, SSE streaming, chống IDOR |
| `adapters/` | `domain`, `ports`, `adapters` | `fastapi`, `psycopg`, `qdrant-client`, `litellm`, `fastembed`, `pypdfium2`, `redis` | Triển khai kỹ thuật đơn nhiệm (`<= 320` dòng/file) |
| `bootstrap.py` & `rag_wiring.py` | Toàn bộ tầng | Nhà máy lắp ráp | Composition Root duy nhất hỗ trợ chế độ `unified` (1-hop) và `distributed` (4 services) |

---

## 3. Kỹ thuật Tối ưu Độ trễ Inference & Cắt giảm Số lượt gọi LLM

<p align="center">
  <img src="docs/diagrams/adaptive-inference-cascade.svg" alt="Thác nước Suy luận 4 Tầng Tối ưu Độ trễ" width="100%"/>
</p>

Hệ thống giải quyết triệt để bài toán giảm độ trễ và tối thiểu hóa số lần gọi LLM thông qua **6 kỹ thuật cốt lõi**:

1. **Phân tích Truy vấn 1 Lượt & Tái sử dụng Vector Nhúng (`0` Nhúng Kép):**
   - `AnswerQueryUseCase` gọi `LegalQueryAnalyzer.analyze(query)` đúng **1 lần duy nhất** ở đầu luồng (chuẩn hóa NFC, mở rộng khẩu ngữ sang pháp điển, trích xuất `Điều/Khoản/Số hiệu`, và dùng Regex ranh giới từ `(?<!\w)...(?!\w)` sửa triệt để lỗi chuỗi con `"ô tô"` nằm trong `"mô tô"`).
   - `MemoizedDenseEmbeddingAdapter` lưu đệm LRU trong RAM giúp **Semantic Cache**, **Conformal Classifier**, **Source Router** và **Qdrant Hybrid Search** dùng chung đúng 1 vector truy vấn (`1` lượt encode thay vì `2–3` lượt).
2. **Cache Câu trả lời 2 Tầng (`L1` Exact Redis + `L2` Guarded Semantic Cache):**
   - Semantic Cache thông thường dễ rò rỉ nghiêm trọng trong luật: câu *"xe máy vượt đèn đỏ"* và *"ô tô vượt đèn đỏ"* có cosine `>0.94` nhưng mức phạt chênh nhau gấp 3 lần!
   - `GuardedSemanticCache` (`domain/semantic_cache.py`) cô lập phân vùng khóa `(cache_version, model_name, vehicle_type, explicit_so_hieu, explicit_dieu, explicit_khoan, asks_fine, asks_point_deduction)` trước khi so khớp cosine $\ge 0.93$, trả lời tức thì các câu diễn đạt lại trong **`<1 ms` với `0` lượt gọi LLM** và an toàn tuyệt đối giữa các loại xe.
3. **Định tuyến Split Conformal & Leo thang `Jev` Thông minh (*FrugalGPT*, *RouteLLM*, *Conformal Prediction*):**
   - `QueryClassifier` kết hợp từ khóa ranh giới từ có cảnh giới ngữ cảnh giao thông (ngăn chặn nhầm các câu hợp lệ chứa từ *"xăng"*, *"thuốc"*, *"vừa"*) với **`SplitConformalCalibrator`** (`domain/conformal_calibrator.py`) tính ngưỡng phân vị bất tương thích $\hat{q}_{1-\alpha}$ trên xác suất softmax của tâm cụm:
     $$C(x) = \{y \in \mathcal{Y} : 1 - \hat{p}(y \mid x) \le \hat{q}_{1-\alpha}\}$$
   - **Vai trò tối ưu của `Jev` (`JevClassifierAdapter`):** Hỗ trợ linh hoạt 2 chế độ triển khai:
     - **Hybrid Escalation (`JEV_ESCALATION_ONLY=true`):** Bộ định tuyến local xử lý ngay trong `<1 ms` khi tập dự đoán Conformal chắc chắn (`|C(x)| == 1`), và chỉ gọi API `Jev` System One khi rơi vào vùng biên mơ hồ (`|C(x)| > 1`), loại bỏ độ trễ mạng quốc tế cho đa số truy vấn.
     - **Offline Distillation Teacher:** Dùng `Jev` gán nhãn tự động kho câu hỏi thực tế offline (`easy / medium / hard / out_of_scope`) để hiệu chỉnh ngưỡng local với `$0` chi phí runtime.
4. **Tầng 2 — Tổng hợp 1-Bước cho câu hỏi `MEDIUM` (`5` lượt LLM $\rightarrow$ `1` lượt LLM):**
   - Các câu hỏi so sánh hoặc điều kiện (`difficulty = medium`, ví dụ: *"So sánh mức phạt nồng độ cồn giữa xe máy và ô tô"*) đi thẳng vào nhánh truy xuất song song đa phương tiện (`ThreadPoolExecutor`) rồi gọi **đúng 1 lượt LLM Synthesis**, bỏ qua toàn bộ vòng lặp phân rã/chấm điểm/viết lại tốn kém.
5. **Tầng 3 — Tách Mệnh đề Đa lỗi Xác định & Chấm điểm `0-LLM` (`9` lượt $\rightarrow$ `1` lượt LLM):**
   - `AgentWorkflowRules.split_compound_query` tự động tách các mệnh đề vi phạm tiếng Việt (*"vừa ... vừa ..."*, *"đồng thời"*, *"kèm theo"*) trong `<0.2 ms` đồng thời bảo toàn chủ ngữ phương tiện cho từng vế (`0` lượt gọi LLM Decompose).
   - Bám sát thiết kế gốc của *CRAG*, `LangGraphAgentAdapter` lọc trực tiếp các điều khoản theo ngưỡng điểm độ liên quan đã hiệu chuẩn (`score_grader_threshold = 0.35` / Cross-Encoder) trong `<0.05 ms` thay vì gửi hàng nghìn token văn bản lên LLM chỉ để lấy mảng boolean (`0` lượt gọi LLM Grader).
6. **SSE Token Streaming & Tương thích Hạ tầng SGLang / vLLM:**
   - Endpoint `POST /query/stream` (`text/event-stream`) và `LiteLLMGenerationAdapter.generate_stream` truyền token theo thời gian thực (`event: metadata` $\rightarrow$ `event: delta` $\rightarrow$ `event: done`), giảm mạnh TTFT cảm nhận của người dùng và tương thích sẵn với **SGLang (`RadixAttention` + `EAGLE-3`)** hoặc **vLLM (`PagedAttention`)** khi tự host.

---

## 4. Thuật toán Truy xuất Thế hệ mới (`DBSF` + `HippoRAG-2 PPR`)

<p align="center">
  <img src="docs/diagrams/mlops-retrieval-flywheel.svg" alt="Vòng đời MLOps Zero-Downtime và Truy xuất DBSF PageRank" width="100%"/>
</p>

1. **Distribution-Based Score Fusion (`Fusion.DBSF` — *Bruch et al.*, ACM TOIS):**
   - Thay thế `RRF` (vốn chỉ xét thứ hạng và bỏ phí độ lớn điểm số) trong `QdrantSearchAdapter`. `DBSF` chuẩn hóa điểm Dense Cosine và Sparse BM25/IDF theo phân phối ứng viên ($\mu \pm 3\sigma$), bảo toàn ưu thế tuyệt đối khi câu hỏi khớp chính xác số hiệu điều khoản với **`0 ms` độ trễ tăng thêm**.
2. **Structural Metadata Booster chuẩn hóa tỷ lệ (`StructuralBooster`):**
   - Phân tách chính xác Điều `7, 14` (`xe_may`), Điều `6, 13, 20, 21` (`oto`) và Điều `8, 16, 19` (`xe_may_chuyen_dung`), ghim trích dẫn `Điều`/`Khoản`/`Số hiệu` tường minh và khớp Điều `18` cho lỗi giấy phép lái xe.
3. **Personalized PageRank Thưa trên Đồ thị Pháp điển (*HippoRAG 2*, ICML 2025):**
   - `PersonalizedPageRank` (`domain/personalized_pagerank.py`) mô hình hóa `LegalReferenceGraph` (`837` điều khoản, `313` cạnh dẫn chiếu chéo, các khoản trừ điểm GPLX `dieu_6_khoan_16` / `dieu_7_khoan_13` và các đoạn cắt `_p1/_p2`) thành ma trận chuyển trạng thái thưa và chạy 6 vòng lặp lũy thừa trong **`<0.4 ms`**:
     $$\pi^{(t+1)} = (1 - \gamma)\, s_0 + \gamma\, P^\top \pi^{(t)}, \quad \gamma = 0.22$$
   - Tự động lan truyền xác suất liên quan qua chuỗi dẫn chiếu đa bước (`Quy tắc ở Luật 36/2024` $\leftrightarrow$ `Khoản phạt tiền ở Nghị định 168` $\leftrightarrow$ `Khoản trừ điểm GPLX`) mà không cần triển khai Graph DB rời bên ngoài.
4. **Cổng Thoát sớm Reranker & Lượng tử hóa Vector trong RAM:**
   - `GatedRerankerAdapter` tự động bỏ qua Cross-Encoder `BAAI/bge-reranker-v2-m3` khi cách biệt điểm top-1 vượt `fast_exit_margin = 0.25`.
   - `QdrantIndexWriterAdapter` hỗ trợ **`INT8` Scalar Quantization (`always_ram=True`)** và **`1-bit` Binary Quantization** kèm `oversampling = 2.0, rescore = True`, nén bộ nhớ `4x–32x` và tăng tốc quét vector bằng tập lệnh SIMD.

---

## 5. Thực nghiệm Benchmark & Bảng Ablation Tái lập được

> Toàn bộ số liệu dưới đây được đo trực tiếp từ kho mã nguồn này (`uv run traffic-law-qa ablation` & `uv run traffic-law-qa matrix-benchmark`).

### 5.1. Bảng Ablation Truy xuất trên `837` Chunks Pháp luật Thật (`22` Ca Kiểm thử Chuẩn)

| Cấp độ Pipeline RAG | Hit@1 | Recall@5 | MRR@5 | nDCG@5 | Grounding Score | Retrieval p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **0. Baseline Hybrid RRF** *(Dense + BM25 thuần)* | `4.55%` | `47.73%` | `0.2152` | `0.2791` | `73.86%` | `136.82` |
| **1. + Mở rộng Khẩu ngữ, Định tuyến Phạt & DBSF** | `27.27%` | `72.73%` | `0.4576` | `0.5200` | `89.77%` | `116.86` |
| **2. + Structural Booster (Phương tiện & Điều/Khoản)** | **`59.09%`** | `86.36%` | **`0.7311`** | `0.7511` | **`97.73%`** | `92.13` |
| **3. + HippoRAG-2 Personalized PageRank (`DBSF + PPR`)** | **`59.09%`** | **`88.64%`** | **`0.7311`** | **`0.7619`** | **`97.73%`** | **`67.53`** |
| **Mức Cải thiện Ròng so với Baseline** | **`+54.54 đ% (13x)`** | **`+40.91 đ%`** | **`+0.5159 (3.40x)`** | **`+0.4828 (2.73x)`** | **`+23.87 đ% (p = 0.000)`** | **`-50.64%`** |

- **Kết quả Cổng Thăng cấp MLOps (`uv run traffic-law-qa mlops-gate`):** `decision: PROMOTE` · `ml_test_score_passed: 4/4` · **95% Bootstrap CI `[94.32%, 100.00%]`** trên điểm thật từng ca · Kiểm định Paired Bootstrap so với Baseline đạt `mean_delta = +0.2386` (`95% CI [+0.1591, +0.3182]`, `p = 0.0`).

### 5.2. Bảng So sánh 3 Thế hệ Kiến trúc Agent trên Câu hỏi Đa Vi phạm

Đo thực tế với `3` hành vi vi phạm đồng thời (`250 ms` RTT giả lập mỗi lần gọi Cloud LLM + truy xuất Qdrant thật):

| Thế hệ Agent | Số lượt gọi LLM / Query | Tổng Độ trễ | Mức Tiết kiệm so với Thế hệ 1 |
|---|---:|---:|---|
| **Thế hệ 1: Vòng lặp LangGraph Tuần tự Cũ** | `9` | `2,645.81 ms` | Baseline |
| **Thế hệ 2: Truy xuất Song song + Gộp lô JSON Grader/Rewriter** | `5` | `1,565.43 ms` | `-44.44%` lượt gọi LLM · `-40.83%` độ trễ |
| **Thế hệ 3: Tách mệnh đề xác định + Chấm điểm `0-LLM` Score Grader** | **`1`** | **`443.18 ms`** | **`-88.89%` lượt gọi LLM · `-83.25%` độ trễ** |

---

## 6. DataOps Tự động, Versioning MLOps Zero-Downtime & Giám sát Drift AIOps

1. **DataOps Tự động hóa Dữ liệu & Kiểm định Toàn vẹn (`ocr-ingest`, `dataops-audit`, `manifest`):**
   - Kiểm tra chữ ký nhị phân magic bytes (`%PDF-`, PNG, JPEG, WEBP), bóc tách văn bản qua Baidu `Unlimited-OCR-2`, khử lỗi OCR tiếng Việt tự động, kiểm định khối lượng/độ phủ mức phạt/tham chiếu chéo và đóng dấu băm bất biến `SHA-256` cho cả dữ liệu lẫn cấu hình embedding.
2. **Versioning Không gian Vector & Chuyển đổi Alias Nguyên tử (`switch-alias`):**
   - Mỗi phiên bản model embedding sinh ra không gian vector riêng biệt và được đặt tên định danh tự động qua `QdrantIndexWriterAdapter.build_versioned_collection_name` (`traffic_law_vn__{model_slug}__{dim}d__{corpus_sha8}`).
   - Phiên bản mới được nạp vào Shadow Collection độc lập (cấm ghi đè `--recreate`), kiểm định qua cổng MLOps rồi chuyển lưu lượng tức thì bằng lệnh `switch-alias` với **`0 ms` downtime**, đồng thời khóa `GuardedSemanticCache` tự động đính kèm tên model embedding để chống nhiễu chéo phiên bản.
3. **So sánh Đa Phiên bản `(Embedding × LLM)` & Kiểm định Paired Bootstrap (`matrix-benchmark`, `mlops-gate`):**
   - Chấm điểm trên mảng điểm thật của từng ca kiểm thử (`per_case_scores`), tính khoảng tin cậy **Bootstrap 95% CI**, kiểm định cặp **Paired Bootstrap** (`mean_delta`, `delta_ci_95`, `p_value`, `non_inferior`), đánh dấu đường biên tối ưu **Pareto Frontier** và kiểm tra đủ **4 trụ cột Google ML Test Score**.
4. **Giám sát SRE Đa cửa sổ & Khoanh vùng Sự cố Tự động (`GET /metrics`, `GET /ops/diagnostics`):**
   - Theo dõi cửa sổ kép `1h`/`5m` (`1:12`) cho độ trễ `p50/p95/p99`, tốc độ đốt Error Budget (`14.4x PAGE`, `3.0x TICKET`), tỷ lệ trượt căn cứ `zero_citation_ratio` và phân rã độ trễ `retrieve_ms` vs. `generate_ms` theo cây chẩn đoán *RCACopilot*.

---

## 7. Cấu trúc Thư mục & Tách biệt Tài nguyên

```text
traffic-law-qa/
├── pyproject.toml                  # Quản lý duy nhất qua uv: dependency, ruff, mypy strict, pytest-cov
├── uv.lock                         # Khóa cứng đồ thị phụ thuộc tái lập 100%
├── Dockerfile                      # Multi-stage non-root (UID 10001) cài trực tiếp từ uv.lock
├── README.md & README.vi.md        # Tài liệu kiến trúc, nghiên cứu & vận hành song ngữ
├── docs/
│   ├── diagrams/                   # Sơ đồ HTML + SVG biên tập chuẩn cathrynlavery/diagram-design
│   ├── decisions/                  # Hồ sơ Quyết định Kiến trúc (ADR-0001 đến ADR-0005)
│   └── jev-classification.md       # Hướng dẫn cấu hình & hiệu chuẩn TypeSafe Jev System One
├── configs/                        # THUẦN TÀI NGUYÊN CẤU HÌNH & SQL DDL (0 file .py)
│   ├── app.toml                    # Server, chế độ triển khai, rate limit, cache exact + semantic, DB
│   ├── inference.toml              # LiteLLM, cấu hình tách mệnh đề xác định & ngưỡng chấm 0-LLM
│   ├── embedding.toml              # Provider (local_torch | fastembed | litellm | http), revision
│   ├── retriever.toml              # DBSF/RRF fusion, quantization, structural boost, PPR graph, rerank gate
│   ├── classifier.toml             # Ngưỡng Conformal quantile, Jev escalation, prototypes, từ khóa
│   ├── legal_lexicon.toml          # Từ điển khẩu ngữ->pháp điển, ánh xạ xe->Điều luật, sửa lỗi OCR
│   ├── ocr.toml & ops.toml         # Cấu hình Baidu Unlimited-OCR, ngưỡng DataOps, MLOps gate, SRE SLO
│   └── sql/                        # sqlite_chat_schema.sql & postgres_chat_schema.sql
├── prompts/                        # Template prompt cho Agent, OCR & mẫu câu phản hồi pháp lý
├── data/                           # 837 điều khoản chuẩn hóa (.jsonl) & bộ câu hỏi Golden Benchmark
├── src/traffic_law_qa/             # Gói mã nguồn Hexagonal (95 modules kiểm tra kiểu nghiêm ngặt)
├── frontend/ & web/                # Giao diện Next.js BFF proxy & Web client tĩnh
└── tests/                          # Bộ test Unit, AST Architecture, Bảo mật/BOLA, Integration (65 tests)
```

---

## 8. Tài liệu Cấu hình & Biến Môi trường

| Phân hệ | File Cấu hình | Biến Môi trường Chính | Thiết lập Mặc định / Production |
|---|---|---|---|
| **Server & Mô hình Chạy** | `configs/app.toml` | `DEPLOYMENT_MODE` (`unified` \| `distributed`), `HOST`, `PORT` | `unified` (1 container hợp nhất, 0 hop nội bộ) |
| **Cache Kép 2 Tầng** | `configs/app.toml` | `CACHE_BACKEND`, `REDIS_URL`, `CACHE_VERSION`, `SEMANTIC_CACHE_ENABLED` | Redis Exact + Guarded Semantic (`>= 0.93`) |
| **Định tuyến Conformal & Jev** | `configs/classifier.toml` | `TYPESAFE_API_KEY`, `JEV_MODEL`, `JEV_MIN_CONFIDENCE`, `JEV_ESCALATION_ONLY` | Từ khóa ranh giới từ + Conformal + Jev tuỳ chọn |
| **Dense Embeddings** | `configs/embedding.toml` | `EMBEDDING_PROVIDER` (`fastembed` \| `local_torch` \| `litellm` \| `http`), `EMBEDDING_MODEL_NAME` | `MemoizedDenseEmbeddingAdapter` (`1x` encode/query) |
| **Truy xuất DBSF + PPR** | `configs/retriever.toml` | `QDRANT_URL`, `QDRANT_COLLECTION`, `QDRANT_FUSION_MODE` (`dbsf` \| `rrf`), `QDRANT_QUANTIZATION` (`none` \| `int8` \| `binary`) | `dbsf` fusion + Structural Booster + `6`-step PPR |
| **Agent Phân tầng & LLM** | `configs/inference.toml` | `LITELLM_MODEL`, `GEMINI_API_KEY`, `RERANKING_ENABLED` | `deterministic_decompose=true`, `score_grader_threshold=0.35` |

---

## 9. Đặc tả HTTP & SSE Streaming API

| Method & Đường dẫn | Xác thực | Mô tả Chức năng |
|---|---|---|
| `GET /health` · `GET /ready` | Công khai | Kiểm tra trạng thái sống & sẵn sàng phục vụ |
| `GET /metrics` | Vận hành | Xuất metric chuẩn Prometheus (`text/plain; version=0.0.4`) |
| `GET /ops/diagnostics` | Vận hành | Chẩn đoán SRE Multi-Burn-Rate & khoanh vùng lỗi gốc RCACopilot |
| `POST /query` | Công khai (Rate Limit) | Hỏi – đáp trả về `answer`, `query_class`, `difficulty`, `cache_hit`, `citations`, `latency_ms`, `stage_timings_ms` |
| `POST /query/stream` | Công khai (Rate Limit) | Truyền luồng SSE giảm TTFT (`event: metadata` $\rightarrow$ `event: delta` $\rightarrow$ `event: done`) |
| `/chat/sessions/*` | Google OAuth2 Bearer | Quản lý phiên & tin nhắn chống IDOR, phân trang con trỏ ký HMAC |
| `POST /encode` · `/retrieve` · `/run` | IAM Nội bộ | Endpoint giao tiếp nội bộ khi chạy chế độ `distributed` |

---

## 10. Sổ tay Lệnh CLI Vận hành

```bash
# Khởi chạy HTTP Server hợp nhất
uv run traffic-law-qa serve --role unified --host 0.0.0.0 --port 8000

# DataOps: Kiểm định 837 điều khoản & xuất bảng băm provenance SHA-256
uv run traffic-law-qa dataops-audit
uv run traffic-law-qa manifest

# DataOps / MLOps: Đánh chỉ mục vào Shadow Collection lượng tử hóa INT8 & đổi Alias zero-downtime
QDRANT_COLLECTION=traffic_law_vn__bge_m3__1024d__a1b2c3d4 QDRANT_QUANTIZATION=int8 uv run traffic-law-qa index
uv run traffic-law-qa switch-alias --alias traffic_law_vn --target traffic_law_vn__bge_m3__1024d__a1b2c3d4

# MLOps: Chạy Ablation 4 tầng DBSF+PPR, so sánh Ma trận Pareto & Cổng thăng cấp Paired-Bootstrap
uv run traffic-law-qa ablation
uv run traffic-law-qa matrix-benchmark
uv run traffic-law-qa mlops-gate

# Đo độ trễ p50/p95/p99 thực tế trên endpoint đang chạy
uv run traffic-law-qa latency --url http://127.0.0.1:8000/query --count 30 --concurrency 5
```

---

## 11. Bảo mật, Quality Gate & Triển khai Cloud Production

```bash
# Chạy trọn bộ Backend Quality Gate (giống hệt .github/workflows/ci.yml)
uv sync --locked
uv lock --check
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run traffic-law-qa dataops-audit
uv run pytest --cov=traffic_law_qa --cov-fail-under=80
```

- **Kiểm soát Bảo mật Chuyên sâu:** Tuyệt đối không lưu khóa bí mật trong code, ràng buộc quyền sở hữu `(id, user_id)` ở mọi câu truy vấn SQL (`404` chống IDOR/BOLA), chặn trường lạ bằng `extra="forbid"`, giới hạn payload `16 KiB`, xác thực chữ ký nhị phân file PDF/ảnh, giới hạn tần suất trượt theo cửa sổ, gắn đầy đủ CSP/Security Headers và chạy container bằng non-root user (`UID 10001`) triển khai tự động qua Terraform lên Google Cloud Run.

---

## 12. Hồ sơ Quyết định Kiến trúc (ADRs) & Nền tảng Big Tech Papers

- [ADR-0001: Kiến trúc Mô-đun Hexagonal Ports-and-Adapters](docs/decisions/0001-hexagonal-modular-architecture.md)
- [ADR-0002: Chiến lược Cloud Inference, Hybrid RAG, Reranking & Dual-Database](docs/decisions/0002-cloud-inference-rag-and-storage.md)
- [ADR-0003: Tối ưu Độ chính xác RAG & Độ trễ Đuôi theo Nghiên cứu Khoa học](docs/decisions/0003-accuracy-and-latency-optimizations.md)
- [ADR-0004: DataOps, Cổng Thăng cấp MLOps & Giám sát SRE/AIOps chuẩn Big Tech](docs/decisions/0004-dataops-mlops-aiops-observability.md)
- [ADR-0005: Thác nước Suy luận Conformal 4 Tầng, DBSF + HippoRAG-2 PPR & Kiểm định Paired-Bootstrap MLOps](docs/decisions/0005-nextgen-inference-dbsf-ppr-and-conformal-mlops.md)
- [ADR-0006: True End-to-End Streaming, Multi-Tier Distributed Guarded Caching & Kiểm định Pháp lý Xác định](docs/decisions/0006-true-streaming-guarded-distributed-cache-and-legal-verifier.md)
- **Bộ Hồ sơ Tối ưu Production & SRE:** [Báo cáo Kiểm toán Hệ thống](docs/optimization/system-audit.md) · [Phân tích Bottleneck & Benchmark](docs/optimization/bottleneck-analysis-and-benchmarks.md) · [Chi phí Cloud/GPU & Capacity](docs/optimization/cloud-gpu-cost-and-capacity.md) · [SRE Runbooks & Hướng dẫn Rollback](docs/optimization/sre-runbooks-and-deployment.md)

**Các Công trình Nghiên cứu Nền tảng được Áp dụng / Hỗ trợ:**
- *PagedAttention / vLLM* (Kwon et al., SOSP 2023) · *RadixAttention / SGLang* (Zheng et al., NeurIPS 2024) · *EAGLE-3 Speculative Decoding* (Li et al., 2025)
- *FrugalGPT* (Chen et al., Stanford, TMLR 2024) · *RouteLLM* (Ong et al., LMSYS/UC Berkeley, ICLR 2025) · *Adaptive-RAG* (Jeong et al., NAACL 2024) · *CRAG* (Yan et al., 2024)
- *An Analysis of Fusion Functions for Hybrid Retrieval (DBSF / CC)* (Bruch et al., ACM TOIS 2023) · *HippoRAG 2* (Gutiérrez et al., ICML 2025) · *Matryoshka Representation Learning* (Kusupati et al., NeurIPS)
- *Conformal Language Modeling / Split Conformal Prediction* (Quach et al., ICLR 2024; Angelopoulos & Bates, 2023) · *Stanford ARES* (Saad-Falcon et al., NAACL 2024) · *Google ML Test Score & TFDV* (Breck et al., MLSys)
