#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8444}"
CERT="${SSL_CERTFILE:-certs/cert.pem}"
KEY="${SSL_KEYFILE:-certs/key.pem}"
WORKERS="${UVICORN_WORKERS:-2}"

mkdir -p data/sessions data/feedback data/session-locks

UVICORN_ARGS=(backend.app:app --host "$HOST" --port "$PORT" --workers "$WORKERS")

if [[ -f "$CERT" && -f "$KEY" ]]; then
  exec uvicorn "${UVICORN_ARGS[@]}" --ssl-certfile "$CERT" --ssl-keyfile "$KEY"
else
  echo "TLS certs missing; starting without HTTPS on port $PORT" >&2
  exec uvicorn "${UVICORN_ARGS[@]}"
fi
