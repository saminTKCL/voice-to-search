from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend import config
from backend.engine import feedback_store
from backend.engine.catalog import load_catalog
from backend.engine.feedback_service import FeedbackError, record_impressions, submit_feedback
from backend.engine.pipeline import RecommendationService
from backend.engine.session import SessionStore
from backend.engine.voice_asr import transcribe_audio
from backend.engine import voice_tts
from backend.engine.voice_tts import synthesize_speech
from backend.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    ImpressionRequest,
    ImpressionResponse,
    RecommendRequest,
    RecommendResponse,
    SpeakRequest,
    TranscribeResponse,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("fitting_room")

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"

_catalog = None
_service: RecommendationService | None = None
_sessions = SessionStore()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _catalog, _service
    from backend.engine.index_snapshot import resolve_active_snapshot_name

    snap = resolve_active_snapshot_name()
    logger.info(
        "Loading catalog (snapshot=%s catalog=%s)",
        snap or "legacy",
        config.CATALOG_PATH if not snap else f"data/indexes/{snap}/catalog.jsonl",
    )
    _catalog = load_catalog()
    _service = RecommendationService(_catalog, _sessions)
    feedback_store.init_db()
    ready = _catalog.embeddings is not None
    logger.info(
        "Catalog=%s intelligence=%s visual_index=%s encoder=%s snapshot=%s feedback_db=%s",
        len(_catalog),
        _catalog.intelligence_count,
        ready,
        _catalog.encoder_name,
        snap or "legacy",
        config.FEEDBACK_DB_PATH,
    )
    yield


app = FastAPI(title="Fitting Room 2.0", version="2.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _svc() -> RecommendationService:
    if _service is None:
        raise HTTPException(503, "Service not ready")
    return _service


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    cat = _catalog
    return HealthResponse(
        status="ok" if cat is not None else "starting",
        catalog_size=len(cat) if cat else 0,
        visual_index_ready=bool(cat and cat.embeddings is not None),
        encoder=(cat.encoder_name if cat else config.VISUAL_ENCODER),
        details={
            "intelligence_count": cat.intelligence_count if cat else 0,
            "embedding_rows": len(cat.embedding_ids) if cat else 0,
        },
    )


@app.post("/v1/recommend", response_model=RecommendResponse)
def recommend(body: RecommendRequest) -> RecommendResponse:
    if not body.message or not body.message.strip():
        raise HTTPException(400, "message is required")
    result = _svc().recommend(body.message.strip(), body.session_id)
    return RecommendResponse(**result)


@app.post("/v1/recommend/stream")
def recommend_stream(body: RecommendRequest) -> StreamingResponse:
    """
    NDJSON progressive recommend:
      {"type":"companion","payload":{message,session_id,searching,...}}
      {"type":"final","payload":{...RecommendResponse fields...}}
    """
    if not body.message or not body.message.strip():
        raise HTTPException(400, "message is required")
    message = body.message.strip()
    session_id = body.session_id

    def _gen():
        try:
            for event in _svc().recommend_events(message, session_id):
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except Exception as exc:  # noqa: BLE001
            logger.exception("recommend stream failed")
            yield json.dumps({"type": "error", "payload": {"message": str(exc)}}) + "\n"

    return StreamingResponse(
        _gen(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/v1/transcribe", response_model=TranscribeResponse)
async def transcribe(file: UploadFile = File(...)) -> TranscribeResponse:
    payload = await file.read()
    if not payload:
        raise HTTPException(400, "empty audio")
    result = transcribe_audio(payload, file.filename)
    return TranscribeResponse(**result)


@app.post("/v1/speak")
async def speak(body: SpeakRequest) -> Response:
    if not body.text.strip():
        raise HTTPException(400, "text is required")
    audio = synthesize_speech(body.text.strip(), model=body.model)
    headers = {}
    if voice_tts.last_tts_ms is not None:
        headers["X-TTS-Ms"] = str(voice_tts.last_tts_ms)
    return Response(content=audio, media_type="audio/mpeg", headers=headers)


@app.post("/v1/voice", response_model=RecommendResponse)
async def voice(
    file: UploadFile = File(...),
    session_id: str | None = Form(default=None),
) -> RecommendResponse:
    payload = await file.read()
    if not payload:
        raise HTTPException(400, "empty audio")
    tr = transcribe_audio(payload, file.filename)
    if not tr["transcript"]:
        raise HTTPException(400, "could not transcribe audio")
    result = _svc().recommend(tr["transcript"], session_id)
    # Surface ASR for voice-only UI (RecommendResponse allows extras)
    result["transcript"] = tr.get("transcript")
    result["transcript_raw"] = tr.get("transcript_raw") or tr.get("transcript")
    result["transcript_normalized"] = tr.get("transcript_normalized")
    result["asr_language"] = tr.get("language")
    result["asr_model"] = tr.get("asr_model")
    result["asr_ms"] = tr.get("asr_ms")
    return RecommendResponse(**result)


@app.post(
    "/v1/recommendations/{recommendation_id}/impressions",
    response_model=ImpressionResponse,
)
def impressions(recommendation_id: str, body: ImpressionRequest) -> ImpressionResponse:
    try:
        result = record_impressions(
            _sessions,
            recommendation_id=recommendation_id,
            session_id=body.session_id,
            session_token=body.session_token,
            product_ids=body.product_ids,
            outfit_ids=body.outfit_ids,
        )
    except FeedbackError as exc:
        raise HTTPException(exc.status, exc.detail) from exc
    return ImpressionResponse(**result)


@app.post("/v1/feedback", response_model=FeedbackResponse)
def feedback(body: FeedbackRequest) -> FeedbackResponse:
    try:
        result = submit_feedback(_sessions, _svc(), body.model_dump())
    except FeedbackError as exc:
        raise HTTPException(exc.status, exc.detail) from exc
    return FeedbackResponse(**result)


@app.get("/v1/feedback/summary")
def feedback_summary(x_admin_token: str | None = Header(default=None)) -> dict:
    expected = (config.FEEDBACK_ADMIN_TOKEN or "").strip()
    if not expected:
        raise HTTPException(403, "admin feedback summary disabled")
    if not x_admin_token or x_admin_token != expected:
        raise HTTPException(403, "invalid admin token")
    return feedback_store.summary_aggregates()


@app.get("/v1/images/{product_id}")
def product_image(product_id: str) -> FileResponse:
    cat = _catalog
    if cat is None:
        raise HTTPException(503, "not ready")
    product = cat.get(product_id)
    if product is None:
        raise HTTPException(404, "unknown product")
    path = product.local_image_path()
    if path is None:
        raise HTTPException(404, "image not cached")
    return FileResponse(path)


@app.get("/")
def index() -> FileResponse:
    page = FRONTEND / "index.html"
    if not page.exists():
        raise HTTPException(404, "frontend missing")
    return FileResponse(page)


if FRONTEND.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND), name="static")
