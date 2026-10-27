# Fitting Room 2.0

Visual-first conversational fashion recommender. Product photographs are the primary fashion evidence. Title, brand, category, and price come from the crawled catalog; color/style/formality are derived offline from images with uncertainty.

## Quick start

```bash
cd "fitting room fashion v2"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1) Ensure images are cached (symlink to old cache is already set up)
python scripts/cache_images.py

# 2) Build visual embeddings for both families, then benchmark (SigLIP2 won on this catalog)
python scripts/embed_images.py --encoder fashion_siglip
python scripts/embed_images.py --encoder siglip2
python scripts/benchmark_encoders.py   # activates the better encoder as data/visual-index/*

# 3) Optional: offline VLM attributes (resumable)
python scripts/extract_visual_attributes.py --workers 4

# 4) Run API + UI (HTTPS on public port 8444; certs in certs/)
./scripts/run_server.sh
```

Open (self-signed cert — browser will warn once):

- `https://160.25.184.100:8444/`
- `https://192.168.1.219:8444/`
- `https://localhost:8444/`

Copy `.env.example` to `.env` and set `OPENAI_API_KEY`. One key powers GPT conversation, vision judging, Whisper ASR, and TTS. Defaults use `gpt-5-mini` with `OPENAI_REASONING_EFFORT=medium` (thinking on). Set the effort to `none` to disable.

## API

| Endpoint | Role |
|---|---|
| `POST /v1/recommend` | Conversational recommend (`recommendation_id`, `session_token` on create) |
| `POST /v1/recommendations/{id}/impressions` | Mark returned products as displayed |
| `POST /v1/feedback` | Product/outfit/pairwise feedback (idempotent; optional session refine) |
| `GET /v1/feedback/summary` | Admin aggregates (`X-Admin-Token`; fail-closed if unset) |
| `POST /v1/transcribe` | Whisper-1 ASR |
| `POST /v1/speak` | OpenAI TTS |
| `POST /v1/voice` | Transcribe + recommend |
| `GET /v1/images/{id}` | Cached product photo |
| `GET /health` | Index readiness |

## Conversational clarification & shopping goals

Pending questions clear only on **fresh evidence** this turn (accepted semantic update, evidenced choice, or `resolution: delegated`) — not merely because a slot was already known. Any language uses the same semantic planner path (no translation dictionaries; no color-only special cases).

**Shopping goals** are versioned and independent of individual retrieval attempts. Per-item **evidence tiers** (displayed / qualified / selected / feedback) distinguish exposure from likes. Success is a structured outcome against the **entire** goal (complete combination when required), not a single SKU after a partial search.

**Goal-bound recovery:** offers belong to the active `goal_id` + `preference_revision`. Proposals need a goal-outcome counterfactual (eligibility → retrieve → judge → outfit judge when relevant)—not eligible-count alone for soft color/style, and not raw similarity. Accept is a transaction (`proposed` → `accepted` → `applied` → `evaluated` → `succeeded`/`failed`). A bounded `recovery_history` blocks repeating known-failed changes under the same conditions. Goal transitions invalidate stale offers before any affirmations are consumed. If no justified next action exists, the assistant explains the limitation and stops—no empty preference-drop loops.

**Response consistency:** recovery/substitution authorization questions are rendered only from a validated live `pending_offer` (goal-bound, unconsumed, concrete `proposed_change`). Clarification uses `pending_question`. Empty-result copy is fact-only—never a generic “relax a constraint” ask without an installed offer.

### Catalog grounding (exploratory vs verified)

The assistant may **search broadly** (exploratory catalog categories) but may **recommend narrowly** only when products satisfy the shopper’s `requested_garment`. Statuses: `verified_match` | `possible_match` | `alternative_only` | `no_verified_match` | `verification_failed`. Unauthorized LLM remaps to parent labels become exploratory candidates—not silent requirement changes. Substitution uses scoped `authorized_alternative` records (offer/goal/item), not a session-wide flag. Prefer “matching products” / honest miss wording over “in stock” or categorical absence claims.

Diagnostic traces: `python eval/capture_goal_recovery_trace.py`

### Semantic relationships & multi-item goals

Corrections resolve deixis to grounded `assistant_suggestions` IDs (`reject_suggestion`); invalid/ambiguous targets do not rewrite `requested_garment`. LLM may propose `equivalent|substitute|complement|related|unrelated`; **substitute/equivalent** offers require catalog membership plus strong product judgment against the original request—not `roles_compatible` or eligible-count alone. Complements add items; they never use the garment-replace path.

Multi-item goals reuse shared `outfit_items` plus optional `coordination_groups`. Ungrouped items run retrieve→judge→select independently (`combination_judge_invoked: false`); each group additionally runs combination judge. Overall completion requires every item fulfilled (and group combo success when grouped). Recovery stays scoped to the failed `item_id`. Mode `multiple_independent_items` covers unrelated multi-buy (e.g. underwear + sneakers) without outfit-failure wording on partial hits.

## Feedback & privacy (Stage 1)

Evidence is stored in SQLite (`FEEDBACK_DB_PATH`, default `data/feedback/fitting_room_feedback.db`) with WAL mode. Feedback improves **the current session** via LLM-interpreted ops; there is no global preference model and no SigLIP retrain from ratings.

- Ratings are durable evidence; session mutation is separate and version-gated (`state_version` + idempotency).
- Training/eval must not treat `considered && !displayed` as negatives; frontend impression ACK sets `displayed`.
- Session-improvement use does **not** imply consent for shared model training. Retain feedback only as long as needed for product quality; purge or anonymize when sessions expire if you expand beyond Stage 1.
- Prefer session-disjoint / time-aware splits for any future offline eval.

```bash
python eval/export_feedback_dataset.py -o eval/feedback_dataset.jsonl --displayed-only
```

## Tests & eval

```bash
pytest -q
python eval/run_cases.py
python eval/run_cases.py --snapshot baseline   # or aarong_stage_a
python eval/judge_relevance.py --results eval/results.jsonl
python eval/export_feedback_dataset.py --displayed-only
```

## Versioned indexes (Aarong Stage A)

Catalog + embeddings publish as one atomic snapshot under `data/indexes/`:

```bash
# Phase 1 — dedupe full Aarong inventory, then floored stratified ~1000 net-new sample
python scripts/import_aarong.py

# Phase 2 — freeze live catalog as baseline; build Stage A SigLIP2 snapshot (does not flip live)
python scripts/freeze_baseline_index.py
python scripts/build_stage_a_snapshot.py

# Phase 3 — paired coverage vs quality eval (baseline vs aarong_stage_a)
python scripts/compare_index_eval.py

# Phase 4 — activate only if gates pass; rollback: python scripts/activate_index.py baseline
python scripts/activate_index.py aarong_stage_a --gates-file eval/paired_index/gates.json
```

`data/indexes/active` is a symlink. Invalid snapshots and failed gates leave the previous active index unchanged. Stage C (full import / incremental indexer) is deferred — see `docs/stage_c_deferred.md`.

## Layout

- `backend/engine/` — session, visual retrieve, eligibility, vision judge, voice, index snapshots
- `scripts/` — offline image cache, VLM attributes, embeddings, Aarong import, index publish
- `data/catalog.crawled.jsonl` — crawl source products
- `data/indexes/{baseline,aarong_stage_a,active}` — versioned catalog + SigLIP2 embeddings
- `data/image-cache/` — product JPEGs
- `data/visual-index/` — legacy embeddings + intelligence.jsonl
- `frontend/` — ChatGPT-inspired visual chat UI
