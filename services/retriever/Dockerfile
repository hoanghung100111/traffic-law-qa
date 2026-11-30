# services/retriever/Dockerfile
FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    fastapi uvicorn httpx \
    fastembed qdrant-client

COPY services/retriever/main.py services/retriever/main.py
COPY services/__init__.py services/__init__.py
COPY services/retriever/__init__.py services/retriever/__init__.py

EXPOSE 8002
CMD uvicorn services.retriever.main:app --host 0.0.0.0 --port ${PORT:-8002}
