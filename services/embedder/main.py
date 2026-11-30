# services/embedder/main.py

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_NAME = "AITeamVN/Vietnamese_Embedding"
MAX_LENGTH = 512
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading {MODEL_NAME} on [{DEVICE}]...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model     = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE).eval()
DENSE_DIM = model.config.hidden_size
print("Model ready.")

app = FastAPI(title="Embedder Service")

class EncodeRequest(BaseModel):
    texts: list[str]

class EncodeResponse(BaseModel):
    embeddings: list[list[float]]
    dim: int

def _encode(texts: list[str]) -> np.ndarray:
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    ).to(DEVICE)
    with torch.no_grad():
        output = model(**encoded)
    mask = encoded["attention_mask"].unsqueeze(-1).float()
    vecs = (output.last_hidden_state * mask).sum(1) / mask.sum(1)
    vecs = torch.nn.functional.normalize(vecs, dim=-1)
    return vecs.cpu().numpy()

@app.get("/health")
def health():
    return {"status": "ok", "device": DEVICE, "dim": DENSE_DIM}

@app.post("/encode", response_model=EncodeResponse)
def encode(req: EncodeRequest):
    if not req.texts:
        raise HTTPException(400, "texts cannot be empty")
    if len(req.texts) > 64:
        raise HTTPException(400, "max 64 texts per call")
    vecs = _encode(req.texts)
    return EncodeResponse(embeddings=vecs.tolist(), dim=vecs.shape[1])
