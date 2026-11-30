# services/gateway/Dockerfile
FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    fastapi uvicorn httpx \
    redis numpy

COPY services/gateway/ services/gateway/
COPY services/__init__.py services/__init__.py

EXPOSE 8000
CMD uvicorn services.gateway.main:app --host 0.0.0.0 --port ${PORT:-8000}
