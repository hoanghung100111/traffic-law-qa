#data/embed_and_index.py

import json
import time
import hashlib
import argparse
import os
import torch
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer, AutoModel
from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams, SparseVectorParams, Distance,
    PointStruct, SparseVector,
    Filter, FieldCondition, Range
)

# ── CONFIG ───────────────────────────────────────────────────────────────
QDRANT_URL  = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_KEY  = os.getenv("QDRANT_KEY")
COLLECTION  = os.getenv("QDRANT_COLLECTION", "traffic_law_vn")
BATCH_SIZE  = 32

FILE_LUAT      = "data/all_chunks_final.jsonl"
FILE_NGHIDINH  = "data/nd168_chunks_v5.jsonl"

# ── ARGS ─────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--recreate", action="store_true",
                    help="Drop và tạo lại collection. Mặc định: upsert vào collection hiện có.")
args = parser.parse_args()

# ── LOAD MODELS ──────────────────────────────────────────────────────────
print("Loading dense model (AITeamVN/Vietnamese_Embedding)...")
tokenizer   = AutoTokenizer.from_pretrained("AITeamVN/Vietnamese_Embedding")
dense_model = AutoModel.from_pretrained("AITeamVN/Vietnamese_Embedding")
device      = "cuda" if torch.cuda.is_available() else "cpu"
dense_model = dense_model.to(device).eval()
DENSE_DIM = dense_model.config.hidden_size
print(f"  Dense model on [{device}]")

print("Loading sparse model (Qdrant/bm25 via fastembed)...")
sparse_model = SparseTextEmbedding("Qdrant/bm25")
print("  Sparse model ready")

# ── QDRANT SETUP ─────────────────────────────────────────────────────────
client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_KEY)

if args.recreate:
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
        print(f"Dropped collection [{COLLECTION}]")
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config={
            "dense": VectorParams(size=DENSE_DIM, distance=Distance.COSINE)
        },
        sparse_vectors_config={
            "sparse": SparseVectorParams()
        }
    )
    print(f"Created collection [{COLLECTION}]")
else:
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config={
                "dense": VectorParams(size=DENSE_DIM, distance=Distance.COSINE)
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams()
            }
        )
        print(f"Created new collection [{COLLECTION}]")
    else:
        info = client.get_collection(COLLECTION)
        print(f"Upserting vào collection hiện có [{COLLECTION}] "
              f"({info.points_count} points hiện tại)")

# ── STABLE POINT ID ───────────────────────────────────────────────────────
def stable_id(chunk_id: str) -> int:
    """MD5-based stable int id — không bị hash randomization giữa các lần chạy."""
    return int(hashlib.md5(chunk_id.encode()).hexdigest(), 16) % (2**63)

# ── NORMALIZE ────────────────────────────────────────────────────────────
def normalize_luat(raw: dict) -> dict:
    m = raw["metadata"]
    return {
        "chunk_id": raw["chunk_id"],
        "text": raw["text_with_context"],
        "payload": {
            "chunk_id":           raw["chunk_id"],
            "chunk_level":        raw["chunk_level"],
            "loai_van_ban":       "luat",
            "so_hieu":            m["so_luat"],
            "ten_luat":           m["ten_luat"],
            "chuong_so":          m.get("chuong_so"),
            "chuong_ten":         m.get("chuong_ten"),
            "muc_so":             m.get("muc_so"),
            "dieu_so":            m.get("dieu_so"),
            "dieu_ten":           m.get("dieu_ten"),
            "khoan_so":           m.get("khoan_so"),
            "diem_range":         m.get("diem_range"),
            "referenced_dieu":    m.get("referenced_dieu", []),
            "parent_dieu_header": m.get("parent_dieu_header"),
            "muc_phat_tu":        None,
            "muc_phat_den":       None,
            "text_preview":       raw["text"][:200],
            "text":               raw["text_with_context"],
        }
    }

def normalize_nghidinh(raw: dict) -> dict:
    m = raw["metadata"]
    return {
        "chunk_id": raw["id"],
        "text": raw["page_content"],
        "payload": {
            "chunk_id":           raw["id"],
            "chunk_level":        "khoan" if m.get("so_khoan") else "dieu",
            "loai_van_ban":       m["loai_van_ban"],
            "so_hieu":            m["so_hieu"],
            "ten_luat":           "NGHỊ ĐỊNH 168/2024/NĐ-CP",
            "chuong_so":          m.get("chuong"),
            "chuong_ten":         None,
            "muc_so":             m.get("muc") or None,
            "dieu_so":            m.get("so_dieu"),
            "dieu_ten":           m.get("ten_dieu"),
            "khoan_so":           m.get("so_khoan"),
            "diem_range":         None,
            "referenced_dieu":    m.get("refs_expanded", []),
            "parent_dieu_header": m.get("parent_id"),
            "muc_phat_tu":        m.get("muc_phat_tu"),
            "muc_phat_den":       m.get("muc_phat_den"),
            "text_preview":       raw["page_content"][:200],
            "text":               raw["page_content"],
        }
    }

# ── LOAD & NORMALIZE ──────────────────────────────────────────────────────
chunks = []
with open(FILE_LUAT, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            chunks.append(normalize_luat(json.loads(line)))

with open(FILE_NGHIDINH, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            chunks.append(normalize_nghidinh(json.loads(line)))

print(f"Total chunks loaded: {len(chunks)}")

# ── DENSE ENCODE ──────────────────────────────────────────────────────────
def encode_dense(texts: list[str]) -> np.ndarray:
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt"
    ).to(device)
    with torch.no_grad():
        output = dense_model(**encoded)
    mask = encoded["attention_mask"].unsqueeze(-1).float()
    vecs = (output.last_hidden_state * mask).sum(1) / mask.sum(1)
    vecs = torch.nn.functional.normalize(vecs, dim=-1)
    return vecs.cpu().numpy()

# ── UPSERT ────────────────────────────────────────────────────────────────
total   = len(chunks)
indexed = 0
t0      = time.time()

for batch_start in range(0, total, BATCH_SIZE):
    batch       = chunks[batch_start : batch_start + BATCH_SIZE]
    texts       = [c["text"] for c in batch]
    dense_vecs  = encode_dense(texts)
    sparse_vecs = list(sparse_model.embed(texts))

    points = []
    for i, chunk in enumerate(batch):
        sv = sparse_vecs[i]
        points.append(
            PointStruct(
                id=stable_id(chunk["chunk_id"]),
                payload=chunk["payload"],
                vector={
                    "dense": dense_vecs[i].tolist(),
                    "sparse": SparseVector(
                        indices=sv.indices.tolist(),
                        values=sv.values.tolist()
                    )
                }
            )
        )

    client.upsert(collection_name=COLLECTION, points=points)
    indexed += len(batch)
    elapsed  = time.time() - t0
    print(f"  [{indexed}/{total}] {elapsed:.1f}s elapsed")

print(f"\nDone. {indexed} chunks indexed in {time.time() - t0:.1f}s")

# ── SANITY CHECK ──────────────────────────────────────────────────────────
info = client.get_collection(COLLECTION)
print(f"Collection total points: {info.points_count}")

# chunks NĐ168 có mức phạt — dùng Range filter thay IsNotNullCondition
result, _ = client.scroll(
    collection_name=COLLECTION,
    scroll_filter=Filter(
        must=[
            FieldCondition(
                key="muc_phat_tu",
                range=Range(gte=1)      # muc_phat_tu >= 1 ↔ not null và > 0
            )
        ]
    ),
    limit=3,
    with_payload=True,
    with_vectors=False
)

print(f"\nSanity — chunks có mức phạt (expect ~153 total):")
for r in result:
    p = r.payload
    print(f"  {p['chunk_id']} | phạt {p['muc_phat_tu']:,}–{p['muc_phat_den']:,} VND")
