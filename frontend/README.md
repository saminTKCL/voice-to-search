# Fitting Room — Next.js UI

Static export is served by FastAPI on **port 8444** (same public URL as the old UI).

## Public URL

**https://160.25.184.100:8444/**  
(also `https://192.168.1.219:8444/` · `https://localhost:8444/`)

```bash
# from repo root
./scripts/build_frontend.sh
docker compose up -d fitting-room --force-recreate
# or: ./scripts/run_server.sh
```

## Local Next.js dev (optional)

API must already be on `:8444`:

```bash
./scripts/run_frontend.sh
# → http://localhost:3001  (calls https://127.0.0.1:8444/v1/…)
```
