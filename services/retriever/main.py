# services/retriever/main.py

import os
import httpx
import numpy as np
from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Filter, FieldCondition, Range,
    MatchValue, SparseVector,
    FusionQuery, Fusion
)
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# ── CONFIG ────────────────────────────────────────────────────
EMBEDDER_URL = os.getenv("EMBEDDER_URL", "http://localhost:8001")
QDRANT_URL   = os.getenv("QDRANT_URL")
QDRANT_KEY   = os.getenv("QDRANT_KEY")
COLLECTION   = os.getenv("QDRANT_COLLECTION", "traffic_law_vn")
TOP_K        = 5

# ── CLIENTS ───────────────────────────────────────────────────
qdrant       = QdrantClient(url=QDRANT_URL, api_key=QDRANT_KEY)
sparse_model = SparseTextEmbedding("Qdrant/bm25")

app = FastAPI(title="Retriever Service")

# ── SCHEMAS ───────────────────────────────────────────────────
class RetrieveRequest(BaseModel):
    query:        str
    top_k:        int = TOP_K
    # source routing — caller hoặc tự detect
    # "nghi_dinh" | "luat" | "all" | None (auto-detect)
    source:       str | None = None

class ChunkResult(BaseModel):
    chunk_id:        str
    score:           float
    loai_van_ban:    str
    so_hieu:         str
    dieu_so:         int | None
    dieu_ten:        str | None
    khoan_so:        int | None
    muc_phat_tu:     int | None
    muc_phat_den:    int | None
    referenced_dieu: list
    text_preview:    str
    text:            str = ""

class RetrieveResponse(BaseModel):
    query:   str
    source_used: str
    results: list[ChunkResult]

# ── HELPERS ───────────────────────────────────────────────────
def get_dense_vector(text: str) -> list[float]:
    resp = httpx.post(
        f"{EMBEDDER_URL}/encode",
        json={"texts": [text]},
        timeout=10.0
    )
    resp.raise_for_status()
    return resp.json()["embeddings"][0]

def get_sparse_vector(text: str) -> SparseVector:
    sv = list(sparse_model.embed([text]))[0]
    return SparseVector(
        indices=sv.indices.tolist(),
        values=sv.values.tolist()
    )

# ── SOURCE AUTO-DETECT ────────────────────────────────────────
# Dựa trên semantic của query — không dùng keyword cứng
# Dùng embedding similarity với prototype text của từng nguồn

_PROTOTYPE_TEXTS = {
    "nghi_dinh": [
        "mức xử phạt vi phạm giao thông",
        "phạt tiền người điều khiển xe",
        "tước quyền sử dụng giấy phép lái xe",
        "trừ điểm giấy phép lái xe",
        "xử phạt vi phạm hành chính đường bộ",
    ],
    "luat": [
        "quy định về phương tiện giao thông đường bộ",
        "điều kiện tham gia giao thông đường bộ",
        "quyền và nghĩa vụ người tham gia giao thông",
        "niên hạn sử dụng xe cơ giới",
        "định nghĩa các loại đường bộ",
    ]
}

_prototype_vecs: dict[str, np.ndarray] = {}

def _load_prototypes():
    global _prototype_vecs
    for source, texts in _PROTOTYPE_TEXTS.items():
        resp = httpx.post(
            f"{EMBEDDER_URL}/encode",
            json={"texts": texts},
            timeout=15.0
        )
        resp.raise_for_status()
        vecs = np.array(resp.json()["embeddings"], dtype=np.float32)
        mean = vecs.mean(axis=0)
        norm = np.linalg.norm(mean)
        _prototype_vecs[source] = mean / norm if norm > 0 else mean
    print(f"[retriever] Source prototypes loaded: {list(_prototype_vecs.keys())}")

def _detect_source(query_embedding: list[float]) -> str:
    """
    So sánh query embedding với prototype của từng nguồn.
    Nếu similarity với nghi_dinh cao hơn luat đáng kể → route nghi_dinh.
    Nếu không rõ ràng → all.
    """
    if not _prototype_vecs:
        return "all"

    qv = np.array(query_embedding, dtype=np.float32)
    scores = {
        src: float(np.dot(qv, pv))
        for src, pv in _prototype_vecs.items()
    }

    best   = max(scores, key=lambda s: scores[s])
    second = min(scores, key=lambda s: scores[s])
    gap    = scores[best] - scores[second]

    # chỉ route khi có sự chênh lệch rõ ràng (gap > 0.05)
    # nếu không chắc → all để không bỏ sót
    if gap > 0.05:
        return best
    return "all"

# ── BUILD QDRANT FILTER ───────────────────────────────────────
def _build_filter(source: str) -> Filter | None:
    if source == "nghi_dinh":
        return Filter(must=[
            FieldCondition(
                key="loai_van_ban",
                match=MatchValue(value="nghi_dinh")
            )
        ])
    if source == "luat":
        return Filter(must=[
            FieldCondition(
                key="loai_van_ban",
                match=MatchValue(value="luat")
            )
        ])
    return None   # "all" — không filter

# ── HYBRID SEARCH ─────────────────────────────────────────────
def _hybrid_search(
    dense_vec:  list[float],
    sparse_vec: SparseVector,
    top_k:      int,
    q_filter:   Filter | None
) -> list:
    return qdrant.query_points(
        collection_name=COLLECTION,
        prefetch=[
            {"query": dense_vec,  "using": "dense",  "limit": top_k * 2},
            {"query": sparse_vec, "using": "sparse", "limit": top_k * 2},
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=top_k,
        query_filter=q_filter,
        with_payload=True,
    ).points

# ── STARTUP ───────────────────────────────────────────────────
@app.on_event("startup")
def startup():
    _load_prototypes()

# ── ENDPOINTS ─────────────────────────────────────────────────
@app.get("/health")
def health():
    info = qdrant.get_collection(COLLECTION)
    return {"status": "ok", "qdrant_points": info.points_count}

@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve(req: RetrieveRequest):
    if not req.query.strip():
        raise HTTPException(400, "query cannot be empty")

    dense_vec  = get_dense_vector(req.query)
    sparse_vec = get_sparse_vector(req.query)

    # xác định source
    if req.source in ("nghi_dinh", "luat", "all"):
        source = req.source   # caller chỉ định rõ
    else:
        source = _detect_source(dense_vec)  # auto-detect

    q_filter = _build_filter(source)

    # search với source đã detect
    results = _hybrid_search(dense_vec, sparse_vec, req.top_k, q_filter)

    # fallback: nếu source cụ thể trả về < 2 chunks → search lại "all"
    if source != "all" and len(results) < 2:
        print(f"[retriever] fallback to 'all' — source '{source}' only got {len(results)}")
        source  = "all"
        results = _hybrid_search(dense_vec, sparse_vec, req.top_k, None)

    print(f"[retriever] source={source}, {len(results)} chunks")

    chunks = []
    for r in results:
        p = r.payload
        chunks.append(ChunkResult(
            chunk_id=p["chunk_id"],
            score=r.score,
            loai_van_ban=p.get("loai_van_ban", ""),
            so_hieu=p.get("so_hieu", ""),
            dieu_so=p.get("dieu_so"),
            dieu_ten=p.get("dieu_ten"),
            khoan_so=p.get("khoan_so"),
            muc_phat_tu=p.get("muc_phat_tu"),
            muc_phat_den=p.get("muc_phat_den"),
            referenced_dieu=p.get("referenced_dieu", []),
            text_preview=p.get("text_preview", ""),
            text=p.get("text", ""),
        ))

    return RetrieveResponse(
        query=req.query,
        source_used=source,
        results=chunks
    )
