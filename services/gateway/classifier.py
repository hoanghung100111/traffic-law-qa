# services/gateway/classifier.py
# Few-shot prototype classifier — 3 class:
#   out_of_scope  : không liên quan luật giao thông
#   simple_legal  : 1 điều khoản là đủ
#   complex_legal : cần cross-reference nhiều điều/luật

import os
import httpx
import numpy as np

EMBEDDER_URL      = os.getenv("EMBEDDER_URL", "http://localhost:8001")
SIMILARITY_THRESH = 0.50

PROTOTYPES: dict[str, list[str]] = {
    "out_of_scope": [
        "thời tiết hôm nay thế nào",
        "giá xăng bao nhiêu",
        "làm thế nào để nấu phở",
        "tỷ giá đô la hôm nay",
        "tin tức bóng đá mới nhất",
        "cách học tiếng anh hiệu quả",
    ],
    "simple_legal": [
        "vượt đèn đỏ xe máy bị phạt bao nhiêu",
        "không đội mũ bảo hiểm phạt tiền bao nhiêu",
        "đi ngược chiều ô tô mức phạt là bao nhiêu",
        "phạt bao nhiêu khi dùng điện thoại lúc lái xe",
        "tốc độ tối đa trong khu dân cư là bao nhiêu",
        "xe máy không có gương chiếu hậu bị xử phạt thế nào",
        "điều 6 nghị định 168 quy định gì",
    ],
    "complex_legal": [
        "người say rượu vượt đèn đỏ bị phạt tổng cộng bao nhiêu",
        "xe máy không bằng lái vừa chạy quá tốc độ thì xử lý thế nào",
        "so sánh mức phạt nồng độ cồn giữa xe máy và ô tô",
        "vi phạm nhiều lỗi cùng lúc có bị cộng dồn mức phạt không",
        "điều kiện để bị tước bằng lái xe theo luật mới nhất",
        "tai nạn giao thông do say rượu trách nhiệm dân sự và hình sự thế nào",
    ],
}

# ── KEYWORD RULES (chạy trước embedding) ─────────────────────
COMPLEX_KEYWORDS = [
    "tổng cộng", "cộng dồn", "đồng thời", "vừa",
    "so sánh", "khác nhau", "trách nhiệm", "hình sự", "dân sự",
    "điều kiện", "trường hợp nào", "nếu vừa", "cả hai",
]

SIMPLE_KEYWORDS = [
    "phạt bao nhiêu", "mức phạt", "bị phạt", "xử phạt",
    "tiền phạt", "phạt tiền", "bao nhiêu tiền",
    "phat bao nhieu", "bi phat", "xu phat", "muc phat",
    "quy định gì", "điều mấy", "khoản mấy",
]

OUT_OF_SCOPE_KEYWORDS = [
    "thời tiết", "xăng", "nấu", "tỷ giá", "bóng đá",
    "tiếng anh", "du lịch", "ăn uống", "chứng khoán",
    "tình yêu", "sức khỏe", "covid", "thuốc",
]

# ── EMBED PROTOTYPES LÚC STARTUP ─────────────────────────────
def _embed(texts: list[str]) -> np.ndarray:
    resp = httpx.post(
        f"{EMBEDDER_URL}/encode",
        json={"texts": texts},
        timeout=15.0
    )
    resp.raise_for_status()
    return np.array(resp.json()["embeddings"], dtype=np.float32)

def _mean_vec(vecs: np.ndarray) -> np.ndarray:
    v = vecs.mean(axis=0)
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v

prototype_vecs: dict[str, np.ndarray] = {}

def load_prototypes():
    global prototype_vecs
    for cls, sentences in PROTOTYPES.items():
        vecs = _embed(sentences)
        prototype_vecs[cls] = _mean_vec(vecs)
    print(f"Classifier prototypes loaded: {list(prototype_vecs.keys())}")

# ── CLASSIFY ─────────────────────────────────────────────────
def classify(query_embedding: list[float], query_text: str = "") -> str:
    q = query_text.lower()

    # bước 1: keyword rules — nhanh, không cần embedding
    if any(k in q for k in OUT_OF_SCOPE_KEYWORDS):
        return "out_of_scope"

    if any(k in q for k in COMPLEX_KEYWORDS):
        return "complex_legal"

    if any(k in q for k in SIMPLE_KEYWORDS):
        return "simple_legal"

    # bước 2: embedding similarity fallback
    if not prototype_vecs:
        return "simple_legal"

    qv = np.array(query_embedding, dtype=np.float32)
    scores = {
        cls: float(np.dot(qv, pv))
        for cls, pv in prototype_vecs.items()
    }
    best_cls   = max(scores, key=lambda c: scores[c])
    best_score = scores[best_cls]

    if best_score < SIMILARITY_THRESH:
        return "out_of_scope"

    return best_cls