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

TTS_MODEL = os.getenv("TTS_MODEL", "tts-1")
TTS_VOICE = os.getenv("TTS_VOICE", "alloy")
# gpt-4o-mini-transcribe is faster than gpt-transcribe for voice turns
ASR_MODEL = os.getenv("ASR_MODEL", "gpt-4o-mini-transcribe")
ASR_NORMALIZE = os.getenv("ASR_NORMALIZE", "0")

# fashion_siglip | siglip2
VISUAL_ENCODER = os.getenv("VISUAL_ENCODER", "siglip2")

HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8444"))

RETRIEVE_TOP_K = int(os.getenv("RETRIEVE_TOP_K", "40"))
JUDGE_TOP_K = int(os.getenv("JUDGE_TOP_K", "6"))
MAX_PRODUCTS = 3

ENCODER_MODELS = {
    "fashion_siglip": "hf-hub:Marqo/marqo-fashionSigLIP",
    "siglip2": "google/siglip2-base-patch16-224",
}

# Feedback / learning (Stage 1)
FEEDBACK_DB_PATH = Path(
    os.getenv("FEEDBACK_DB_PATH", str(DATA_DIR / "feedback" / "fitting_room_feedback.db"))
)
if not FEEDBACK_DB_PATH.is_absolute():
    FEEDBACK_DB_PATH = ROOT / FEEDBACK_DB_PATH
FEEDBACK_ADMIN_TOKEN = os.getenv("FEEDBACK_ADMIN_TOKEN", "")
APP_VERSION = os.getenv("APP_VERSION", "2.0.0")
PRODUCT_JUDGE_VERSION = os.getenv("PRODUCT_JUDGE_VERSION", "version_1")
OUTFIT_JUDGE_VERSION = os.getenv("OUTFIT_JUDGE_VERSION", "version_1")
