# Fitting Room API + static Next.js UI (frontend/out).
# Catalog DBs (Postgres embeddings + SQL Server products) stay external via .env.

FROM node:22-bookworm-slim AS frontend-build
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build && test -f out/index.html

FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/cache/huggingface \
    TRANSFORMERS_CACHE=/cache/huggingface \
    TORCH_HOME=/cache/torch \
    CUDA_VISIBLE_DEVICES= \
    HOST=0.0.0.0 \
    PORT=8444

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
      curl \
      freetds-bin \
      freetds-dev \
      libjpeg62-turbo-dev \
      zlib1g-dev \
      libpng-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip \
 && pip install -r requirements.txt

COPY backend ./backend
COPY --from=frontend-build /frontend/out ./frontend/out
COPY scripts/docker-entrypoint.sh /docker-entrypoint.sh
RUN chmod +x /docker-entrypoint.sh \
 && mkdir -p /app/data/sessions /app/data/feedback /app/certs /cache/huggingface /cache/torch

EXPOSE 8444

HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=5 \
  CMD curl -skf "https://127.0.0.1:${PORT}/health" \
    || curl -sf "http://127.0.0.1:${PORT}/health" \
    || exit 1

ENTRYPOINT ["/docker-entrypoint.sh"]
