# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:0.11.20 AS uv
FROM python:3.12-slim
WORKDIR /app
ENV UV_LINK_MODE=copy UV_NO_CACHE=1 PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:${PATH}" UVICORN_HOST=0.0.0.0 UVICORN_PORT=8000 \
    OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
COPY pyproject.toml uv.lock ./
ARG MODEL=baseline
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv \
    case "$MODEL" in \
      baseline) uv sync --frozen --no-dev --no-install-project ;; \
      rubert) uv sync --frozen --no-dev --no-install-project --extra rubert ;; \
      *) exit 2 ;; \
    esac
COPY toxicity ./toxicity
USER 10001:10001
EXPOSE 8000
CMD ["uvicorn", "toxicity.api:app", "--no-access-log"]
