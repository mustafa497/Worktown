# Worktown API (FastAPI): builder backend + WhatsApp webhook.
# Runs on any Docker host that gives you a persistent volume (Railway, Render, Fly.io).
# Mount the volume at /data: clients/ and data/worktown.db live there (WORKTOWN_ROOT).
# The builder UI (web/) deploys separately, to Vercel.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.5 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/app/models \
    WORKTOWN_ROOT=/data

WORKDIR /app

# Dependencies first, so code-only changes reuse this layer.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev

# Bake the embedding model (~220 MB) into the image so a cold start doesn't download it.
RUN python -c "from fastembed import TextEmbedding; from worktown.embed import DEFAULT_MODEL; TextEmbedding(model_name=DEFAULT_MODEL)"
# ...and the reranker (80 MB) that orders search results.
RUN python -c "from worktown.rerank import CrossEncoderReranker; CrossEncoderReranker()"

# Seed for the first boot on an empty volume (see deploy/start.sh).
COPY clients ./seed/clients
COPY deploy/start.sh ./start.sh

EXPOSE 8000
CMD ["sh", "/app/start.sh"]
