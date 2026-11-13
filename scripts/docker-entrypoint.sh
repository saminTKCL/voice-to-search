#!/usr/bin/env bash
# Same process model as scripts/run_server.sh — API paths/payloads unchanged.
set -euo pipefail
cd /app

mkdir -p data/sessions data/feedback data/session-locks

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8444}"
CERT="${SSL_CERTFILE:-certs/cert.pem}"
KEY="${SSL_KEYFILE:-certs/key.pem}"
WORKERS="${UVICORN_WORKERS:-2}"

# Relative paths resolve from /app (backend.config ROOT)
if [[ ! "$CERT" = /* ]]; then CERT="/app/${CERT}"; fi
if [[ ! "$KEY" = /* ]]; then KEY="/app/${KEY}"; fi

echo "Fitting Room starting host=${HOST} port=${PORT} workers=${WORKERS} cuda='${CUDA_VISIBLE_DEVICES:-}'"

UVICORN_ARGS=(backend.app:app --host "$HOST" --port "$PORT" --workers "$WORKERS")

if [[ -f "$CERT" && -f "$KEY" ]]; then
  exec uvicorn "${UVICORN_ARGS[@]}" --ssl-certfile "$CERT" --ssl-keyfile "$KEY"
else
  echo "TLS certs missing at ${CERT} / ${KEY}; starting without HTTPS" >&2
  exec uvicorn "${UVICORN_ARGS[@]}"
fi
