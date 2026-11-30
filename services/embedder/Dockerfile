# services/embedder/Dockerfile
FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    fastapi uvicorn \
    torch --index-url https://download.pytorch.org/whl/cpu \
    transformers

COPY services/embedder/main.py services/embedder/main.py
COPY services/__init__.py services/__init__.py
COPY services/embedder/__init__.py services/embedder/__init__.py

ENV HF_HUB_DISABLE_SYMLINKS_WARNING=1

EXPOSE 8001
CMD uvicorn services.embedder.main:app --host 0.0.0.0 --port ${PORT:-8001}
