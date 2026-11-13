#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/frontend"

if [[ ! -d node_modules ]]; then
  npm install
fi

npm run build
test -f out/index.html
echo "Built Next.js static export → frontend/out (serve via https://<host>:8444/)"
