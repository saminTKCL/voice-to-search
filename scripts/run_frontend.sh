#!/usr/bin/env bash
# Local Next.js dev (API must be on :8444). Public users use https://<ip>:8444/ after build.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/frontend"

if [[ ! -d node_modules ]]; then
  npm install
fi

if [[ ! -f .env.local ]]; then
  cp .env.local.example .env.local
fi

export NEXT_PUBLIC_API_BASE_URL="${NEXT_PUBLIC_API_BASE_URL:-https://127.0.0.1:8444}"
PORT="${FRONTEND_PORT:-3001}"
HOST="${FRONTEND_HOST:-0.0.0.0}"

echo "Next.js DEV http://${HOST}:${PORT} → API ${NEXT_PUBLIC_API_BASE_URL}" >&2
echo "Public URL stays https://<host>:8444/ after ./scripts/build_frontend.sh + API restart" >&2
exec npm run dev -- --hostname "$HOST" --port "$PORT"
