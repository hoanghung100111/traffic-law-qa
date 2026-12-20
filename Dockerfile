FROM python:3.11-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.12.3 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src/ src/
RUN uv sync --frozen --no-dev

FROM python:3.11-slim AS runtime

RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p /home/appuser/.cache/huggingface /home/appuser/.cache/fastembed /app/data \
    && chown -R appuser:appgroup /home/appuser/.cache /app

WORKDIR /app

COPY --from=builder --chown=appuser:appgroup /app/.venv /app/.venv
COPY --chown=appuser:appgroup src/ src/
COPY --chown=appuser:appgroup configs/ configs/
COPY --chown=appuser:appgroup prompts/ prompts/
COPY --chown=appuser:appgroup web/ web/
COPY --chown=appuser:appgroup data/all_chunks_final.jsonl data/nd168_chunks_v5.jsonl data/eval_test_cases.json data/

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    HF_HOME="/home/appuser/.cache/huggingface" \
    FASTEMBED_CACHE_PATH="/home/appuser/.cache/fastembed" \
    SERVICE_ROLE=unified \
    PORT=8000

USER appuser

# Build-time DataOps & Reference Graph integrity verification (fails image build if corpus missing)
RUN traffic-law-qa dataops-audit

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/ready', timeout=3)"

CMD ["sh", "-c", "exec traffic-law-qa serve --role ${SERVICE_ROLE:-unified} --host 0.0.0.0 --port ${PORT:-8000}"]
