from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.getenv("DATA_DIR", str(ROOT / "data")))
if not DATA_DIR.is_absolute():
    DATA_DIR = ROOT / DATA_DIR

CATALOG_PATH = DATA_DIR / "catalog.crawled.jsonl"
IMAGE_CACHE_DIR = DATA_DIR / "image-cache"
VISUAL_INDEX_DIR = DATA_DIR / "visual-index"
INTELLIGENCE_PATH = VISUAL_INDEX_DIR / "intelligence.jsonl"
EMBEDDINGS_PATH = VISUAL_INDEX_DIR / "image_embeddings.npy"
MANIFEST_PATH = VISUAL_INDEX_DIR / "manifest.json"

# Atomic versioned catalog+embedding snapshots (preferred when present)
INDEXES_DIR = Path(os.getenv("INDEXES_DIR", str(DATA_DIR / "indexes")))
if not INDEXES_DIR.is_absolute():
    INDEXES_DIR = ROOT / INDEXES_DIR
# Optional override: INDEX_SNAPSHOT=baseline|aarong_stage_a (eval without flipping active)
INDEX_SNAPSHOT = os.getenv("INDEX_SNAPSHOT", "").strip()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
# gpt-5-mini supports vision + reasoning_effort (thinking). gpt-4.1-mini does not.
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5-mini")
# none|minimal|low|medium|high|xhigh|max — non-none turns thinking on
# minimal keeps dialog usable with less latency than low/medium
OPENAI_REASONING_EFFORT = os.getenv("OPENAI_REASONING_EFFORT", "minimal").strip().lower()
# Vision/outfit judges: keep thinking cheap (gpt-5-mini rejects effort=none)
OPENAI_JUDGE_MODEL = os.getenv("OPENAI_JUDGE_MODEL", "").strip() or OPENAI_MODEL
OPENAI_JUDGE_REASONING_EFFORT = os.getenv(
    "OPENAI_JUDGE_REASONING_EFFORT", "minimal"
).strip().lower()
OPENAI_TIMEOUT_SECONDS = float(os.getenv("OPENAI_TIMEOUT_SECONDS", "120"))
# Must cover reasoning tokens + visible JSON; raise if judges truncate
OPENAI_MAX_OUTPUT_TOKENS = int(os.getenv("OPENAI_MAX_OUTPUT_TOKENS", "4000"))

# gpt-4o-mini-tts supports multilingual `instructions`; tts-1 does not
TTS_MODEL = os.getenv("TTS_MODEL", "gpt-4o-mini-tts")
TTS_VOICE = os.getenv("TTS_VOICE", "alloy")
# 0 = no TTS prefetch / no /v1/speak audio (faster final cards); 1 = enable speech
ENABLE_TTS = os.getenv("ENABLE_TTS", "0").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
# gpt-4o-mini-transcribe is faster than gpt-transcribe for voice turns
ASR_MODEL = os.getenv("ASR_MODEL", "gpt-4o-mini-transcribe")
ASR_NORMALIZE = os.getenv("ASR_NORMALIZE", "0")

# OpenAI Realtime API (WebRTC duplex voice conversation) — GA models
REALTIME_MODEL = (
    os.getenv("REALTIME_MODEL", "gpt-realtime-2.1-mini").strip() or "gpt-realtime-2.1-mini"
)
# marin/cedar = best Realtime quality; marin handles Bangla garment terms more clearly than alloy
REALTIME_VOICE = os.getenv("REALTIME_VOICE", "marin").strip() or "marin"
# Fast lightweight model for filtering conversation into search criteria
FILTER_LLM_MODEL = os.getenv("FILTER_LLM_MODEL", "").strip() or OPENAI_MODEL
FILTER_LLM_REASONING_EFFORT = os.getenv("FILTER_LLM_REASONING_EFFORT", "minimal").strip().lower()

# Live VTO only — FashionSigLIP must match Postgres EMBED_MODEL_ID
VISUAL_ENCODER = os.getenv("VISUAL_ENCODER", "fashion_siglip").strip() or "fashion_siglip"

HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8444"))

RETRIEVE_TOP_K = int(os.getenv("RETRIEVE_TOP_K", "60"))
JUDGE_TOP_K = int(os.getenv("JUDGE_TOP_K", "3"))
MAX_PRODUCTS = int(os.getenv("MAX_PRODUCTS", "40"))
# When false: skip vision LLM judge; rank by embedding retrieval only
ENABLE_PRODUCT_JUDGE = os.getenv("ENABLE_PRODUCT_JUDGE", "0").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}

ENCODER_MODELS = {
    "fashion_siglip": "hf-hub:Marqo/marqo-fashionSigLIP",
    "siglip2": "google/siglip2-base-patch16-224",
}

# Live VTO catalog (Postgres pgvector + SQL Server) — read-only SELECT only
EMBED_DATABASE_URL = os.getenv("EMBED_DATABASE_URL", "").strip()
EMBED_SSLMODE = os.getenv("EMBED_SSLMODE", "disable").strip() or "disable"
EMBED_MODEL_ID = os.getenv(
    "EMBED_MODEL_ID", "marqo-fashionsiglip-v1-sam-vto-v1"
).strip()
VTO_MSSQL_SERVER = os.getenv("VTO_MSSQL_SERVER", "").strip()
VTO_MSSQL_DATABASE = os.getenv("VTO_MSSQL_DATABASE", "VTO_Pro").strip()
VTO_MSSQL_USER = os.getenv("VTO_MSSQL_USER", "").strip()
VTO_MSSQL_PASSWORD = os.getenv("VTO_MSSQL_PASSWORD", "")
VTO_IMAGE_BASE_URL = os.getenv("VTO_IMAGE_BASE_URL", "").strip().rstrip("/")


def catalog_backend() -> str:
    """Runtime catalog is always live VTO (read-only). Local demo snapshots are not used."""
    return "vto"


def require_vto_config() -> None:
    missing = []
    if not EMBED_DATABASE_URL:
        missing.append("EMBED_DATABASE_URL")
    if not VTO_MSSQL_SERVER:
        missing.append("VTO_MSSQL_SERVER")
    if not VTO_MSSQL_USER:
        missing.append("VTO_MSSQL_USER")
    if missing:
        raise RuntimeError(
            "Live VTO catalog required (local demo catalog removed). "
            f"Set: {', '.join(missing)}"
        )


# Never silently use siglip2 against FashionSigLIP embeddings
if VISUAL_ENCODER == "siglip2":
    VISUAL_ENCODER = "fashion_siglip"

# Feedback / learning (Stage 1)
FEEDBACK_DB_PATH = Path(
    os.getenv("FEEDBACK_DB_PATH", str(DATA_DIR / "feedback" / "fitting_room_feedback.db"))
)
if not FEEDBACK_DB_PATH.is_absolute():
    FEEDBACK_DB_PATH = ROOT / FEEDBACK_DB_PATH
FEEDBACK_ADMIN_TOKEN = os.getenv("FEEDBACK_ADMIN_TOKEN", "")
SESSION_DB_PATH = Path(
    os.getenv("SESSION_DB_PATH", str(DATA_DIR / "sessions" / "fitting_room_sessions.db"))
)
if not SESSION_DB_PATH.is_absolute():
    SESSION_DB_PATH = ROOT / SESSION_DB_PATH
SESSION_TTL_SECONDS = int(os.getenv("SESSION_TTL_SECONDS", str(60 * 60 * 24 * 7)))
SESSION_LOCK_DIR = Path(
    os.getenv("SESSION_LOCK_DIR", str(DATA_DIR / "session-locks"))
)
if not SESSION_LOCK_DIR.is_absolute():
    SESSION_LOCK_DIR = ROOT / SESSION_LOCK_DIR
SESSION_LOCK_TIMEOUT_SECONDS = float(os.getenv("SESSION_LOCK_TIMEOUT_SECONDS", "60"))
# Cross-worker voice admission (shared SQLite counter; legacy voice stream)
MAX_IN_FLIGHT_VOICE = int(os.getenv("MAX_IN_FLIGHT_VOICE", "120"))
VOICE_INFLIGHT_DB_PATH = Path(
    os.getenv(
        "VOICE_INFLIGHT_DB_PATH",
        str(DATA_DIR / "sessions" / "voice_inflight.db"),
    )
)
if not VOICE_INFLIGHT_DB_PATH.is_absolute():
    VOICE_INFLIGHT_DB_PATH = ROOT / VOICE_INFLIGHT_DB_PATH
# Cross-worker recommend admission (shared SQLite); 429 when full
MAX_IN_FLIGHT_RECOMMEND = max(1, int(os.getenv("MAX_IN_FLIGHT_RECOMMEND", "8")))
RECOMMEND_INFLIGHT_DB_PATH = Path(
    os.getenv(
        "RECOMMEND_INFLIGHT_DB_PATH",
        str(DATA_DIR / "sessions" / "recommend_inflight.db"),
    )
)
if not RECOMMEND_INFLIGHT_DB_PATH.is_absolute():
    RECOMMEND_INFLIGHT_DB_PATH = ROOT / RECOMMEND_INFLIGHT_DB_PATH
# Drop leases left by crashed workers (seconds)
RECOMMEND_INFLIGHT_LEASE_TTL_SECONDS = float(
    os.getenv("RECOMMEND_INFLIGHT_LEASE_TTL_SECONDS", "180")
)
# Max garments searched per recommend call (matches parallel retrieve pool)
MAX_RECOMMEND_ITEMS = max(1, int(os.getenv("MAX_RECOMMEND_ITEMS", "4")))
# Default 2: each worker loads the visual encoder; 4+ hurts single-box latency/RAM.
UVICORN_WORKERS = max(1, int(os.getenv("UVICORN_WORKERS", "2")))
APP_VERSION = os.getenv("APP_VERSION", "2.0.0")
PRODUCT_JUDGE_VERSION = os.getenv("PRODUCT_JUDGE_VERSION", "version_1")
OUTFIT_JUDGE_VERSION = os.getenv("OUTFIT_JUDGE_VERSION", "version_1")
