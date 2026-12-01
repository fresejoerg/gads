# GADS app image for the hosted deployment (approach_docs/032 §11): one image, two
# services (backend: uvicorn, streamlit: the UI). Build context = the repo root:
#   docker compose -f deploy/hosted/compose.yaml build
# Only code ships: Dockerfile.dockerignore whitelists src/, specs/, the lock and the UI
# theme. No research data, ledgers, logs or .env reach the image.
FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.9.21 /uv /usr/local/bin/uv

# PYTHONUNBUFFERED: block-buffered stdout made backend.log useless as a liveness signal
# locally; container logs must stream.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Dependencies first (cached unless the lock changes), exactly as locked.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY specs ./specs
COPY .streamlit/config.toml ./.streamlit/config.toml

ENV PATH=/app/.venv/bin:$PATH \
    PYTHONPATH=/app/src \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# The commit this image was built from (compose passes it). Shown in logs; runs can stamp it.
ARG GADS_COMMIT=unknown
ENV GADS_COMMIT=$GADS_COMMIT

# Unprivileged user. /app/research is the hosted environment's own research dir (ledgers,
# scorecards, per-user error ledgers): a volume, never the local research/ (032 §10).
RUN useradd --create-home --uid 1000 gads \
    && mkdir -p /app/research /data/workspaces /data/datasets \
    && chown -R gads:gads /app/research /data
USER gads

EXPOSE 8001 8003
CMD ["uvicorn", "gads.core.server:app", "--host", "0.0.0.0", "--port", "8001"]
