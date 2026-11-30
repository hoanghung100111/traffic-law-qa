# services/gateway/main.py
# Entry point duy nhất — ghép cache + classifier + router

import os
import httpx
import logging
import redis
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from services.gateway.cache import SemanticCache
from services.gateway.classifier import classify, load_prototypes

EMBEDDER_URL  = os.getenv("EMBEDDER_URL",  "http://localhost:8001")
RETRIEVER_URL = os.getenv("RETRIEVER_URL", "http://localhost:8002")
AGENT_URL     = os.getenv("AGENT_URL",     "http://localhost:8003")

app   = FastAPI(title="Gateway Service")
cache = SemanticCache()
logger = logging.getLogger(__name__)

# ── STARTUP ───────────────────────────────────────────────────
@app.on_event("startup")
def startup():
    load_prototypes()   # embed prototype sentences một lần

# ── SCHEMAS ───────────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    query:        str
    answer:       str
    query_class:  str
    cache_hit:    bool
    citations:    list[str] = []

# ── HELPERS ───────────────────────────────────────────────────
def get_embedding(text: str) -> list[float]:
    resp = httpx.post(
        f"{EMBEDDER_URL}/encode",
        json={"texts": [text]},
        timeout=10.0
    )
    resp.raise_for_status()
    return resp.json()["embeddings"][0]

def call_retriever(query: str, source: str = "all") -> dict:
    resp = httpx.post(
        f"{RETRIEVER_URL}/retrieve",
        json={"query": query, "source": source},
        timeout=15.0
    )
    resp.raise_for_status()
    return resp.json()

def call_agent(query: str) -> dict:
    resp = httpx.post(
        f"{AGENT_URL}/run",
        json={"query": query},
        timeout=60.0
    )
    resp.raise_for_status()
    return resp.json()

# def has_phat_keyword(query: str) -> bool:
#     keywords = [
#         "phạt", "phat", "xử phạt", "mức phạt", "bị phạt",
#         "tiền phạt", "xử lý", "bao nhiêu tiền", "bao nhiêu",
#         "vượt đèn", "vuot den", "ngược chiều", "nguoc chieu",
#         "nồng độ cồn", "nong do con", "không đội", "khong doi",
#         "quá tốc độ", "qua toc do",
#     ]
#     q = query.lower()
#     return any(k in q for k in keywords)

def build_simple_answer(query: str, retriever_result: dict) -> QueryResponse:
    """
    Dùng chunks từ retriever để build answer đơn giản (không qua LLM).
    Giai đoạn này trả text thô — sau khi có agent/LLM thì thay thế.
    """
    chunks = retriever_result.get("results", [])
    if not chunks:
        return QueryResponse(
            query=query,
            answer="Không tìm thấy thông tin liên quan trong cơ sở dữ liệu pháp lý.",
            query_class="simple_legal",
            cache_hit=False,
        )

    citations = []
    lines     = []

    for c in chunks[:3]:
        dieu  = c.get("dieu_so")
        khoan = c.get("khoan_so")
        hieu  = c.get("so_hieu", "")
        tu    = c.get("muc_phat_tu")
        den   = c.get("muc_phat_den")
        preview = c.get("text") or c.get("text_preview", "")

        ref = f"Điều {dieu}" + (f" Khoản {khoan}" if khoan else "")
        ref += f" — {hieu}"
        citations.append(ref)

        if tu and den:
            lines.append(
                f"• {ref}: phạt từ {tu:,} đến {den:,} VND\n  {preview}"
            )
        else:
            lines.append(f"• {ref}: {preview}")

    answer = "\n".join(lines)
    return QueryResponse(
        query=query,
        answer=answer,
        query_class="simple_legal",
        cache_hit=False,
        citations=citations,
    )

# ── MAIN ENDPOINT ─────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    q = req.query.strip()
    if not q:
        raise HTTPException(400, "query cannot be empty")

    # ── Bước 1: embed query ───────────────────────────────────
    try:
        cached = cache.get(q)
    except (redis.RedisError, ValueError):
        logger.warning("Cache lookup failed", exc_info=True)
        cached = None
    if cached:
        cached["cache_hit"] = True
        return QueryResponse(**cached)

    # ── Bước 3: classify ──────────────────────────────────────
    emb = get_embedding(q)
    query_class = classify(emb, query_text=q)

    # ── Bước 4: route ─────────────────────────────────────────
    if query_class == "out_of_scope":
        response = QueryResponse(
            query=q,
            answer="Xin lỗi, tôi chỉ có thể trả lời các câu hỏi liên quan "
                   "đến luật giao thông đường bộ Việt Nam.",
            query_class="out_of_scope",
            cache_hit=False,
        )

    elif query_class == "simple_legal":
        # source=None → retriever tự auto-detect từ embedding
        retriever_result = call_retriever(query=q)
        response = build_simple_answer(q, retriever_result)
        response.query_class = "simple_legal"

    else:  # complex_legal
        try:
            agent_result = call_agent(q)
            response = QueryResponse(
                query=q,
                answer=agent_result.get("answer", ""),
                query_class="complex_legal",
                cache_hit=False,
                citations=agent_result.get("citations", []),
            )
        except httpx.HTTPError:
            logger.warning("Agent request failed; using retrieval fallback", exc_info=True)
            # agent chưa có hoặc lỗi → fallback về simple path
            retriever_result = call_retriever(query=q)
            response = build_simple_answer(q, retriever_result)
            response.query_class = "complex_legal"

    # ── Bước 5: lưu cache ─────────────────────────────────────
    if query_class != "out_of_scope":
        try:
            cache.set(q, response.model_dump())
        except redis.RedisError:
            logger.warning("Cache write failed", exc_info=True)

    return response

