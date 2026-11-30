# services/agent/Dockerfile
FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    fastapi uvicorn httpx \
    langgraph google-generativeai

COPY services/agent/ services/agent/
COPY services/__init__.py services/__init__.py

EXPOSE 8003
CMD uvicorn services.agent.graph:app --host 0.0.0.0 --port ${PORT:-8003}
