from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import Body, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend import config
from backend.engine.catalog import CatalogIndex, load_catalog_vto
from backend.engine.recommend_inflight import recommend_slot
from backend.engine.simple_recommend import (
    create_realtime_session,
    recommend_from_conversation,
)
from backend.engine.visual_encoder import VisualEncoder, get_encoder
from backend.schemas import (
    ConversationRecommendRequest,
    ConversationRecommendResponse,
    HealthResponse,
    RealtimeSessionRequest,
    RealtimeSessionResponse,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("fitting_room")

ROOT = Path(__file__).resolve().parents[1]
# Next.js `output: "export"` build (./scripts/build_frontend.sh → frontend/out)
FRONTEND_OUT = ROOT / "frontend" / "out"

_catalog: CatalogIndex | None = None
_encoder: VisualEncoder | None = None

OPENAPI_TAGS = [
    {
        "name": "health",
        "description": "Service readiness",
    },
    {
        "name": "realtime",
        "description": "OpenAI Realtime WebRTC session helpers",
    },
    {
        "name": "recommend",
        "description": "Conversation → product recommendations",
    },
]


def _get_catalog() -> CatalogIndex:
    if _catalog is None:
        raise HTTPException(503, "Service not ready")
    return _catalog


def _get_encoder() -> VisualEncoder:
    global _encoder
    if _encoder is None:
        cat = _get_catalog()
        key = cat.encoder_name if cat.encoder_name in config.ENCODER_MODELS else config.VISUAL_ENCODER
        _encoder = get_encoder(key)
    return _encoder


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _catalog, _encoder

    config.require_vto_config()
    logger.info(
        "Loading live VTO catalog (Postgres embeddings + SQL Server products, read-only)"
    )
    _catalog = load_catalog_vto()
    try:
        _get_encoder().warm()
    except Exception as exc:  # noqa: BLE001 — warm is best-effort; search still works cold
        logger.warning("Visual encoder warm failed (first search may be slow): %s", exc)
    ready = bool(getattr(_catalog, "visual_index_ready", False))
    logger.info(
        "Catalog=%s categories=%s visual_index=%s encoder=%s backend=vto embed_model=%s uvicorn_workers=%s frontend_out=%s",
        len(_catalog),
        len(_catalog.categories),
        ready,
        _catalog.encoder_name,
        config.EMBED_MODEL_ID,
        config.UVICORN_WORKERS,
        FRONTEND_OUT.exists(),
    )
    yield


app = FastAPI(
    title="Fitting Room 2.0",
    version="2.0.0",
    description=(
        "Voice shopping API: mint a Realtime ephemeral key, talk in the browser, "
        "then `POST /v1/recommend/from-conversation` for product id matches.\n\n"
        "Swagger UI: `/docs` · ReDoc: `/redoc` · OpenAPI JSON: `/openapi.json`"
    ),
    lifespan=lifespan,
    openapi_tags=OPENAPI_TAGS,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["health"],
    summary="Health",
)
def health() -> HealthResponse:
    """Service readiness."""
    cat = _catalog
    ready = bool(
        cat
        and (
            getattr(cat, "visual_index_ready", False)
            or cat.embeddings is not None
        )
    )
    return HealthResponse(status="ok" if ready else "starting")



@app.post(
    "/v1/realtime/session",
    response_model=RealtimeSessionResponse,
    tags=["realtime"],
    summary="Mint Realtime session",
    responses={502: {"description": "OpenAI client_secrets failed"}},
)
async def realtime_session(
    req: Optional[RealtimeSessionRequest] = Body(default=None),
) -> dict[str, Any]:
    """Mint an ephemeral OpenAI Realtime client secret (`ek_…`) for browser WebRTC.

    Client should use `value` or `client_secret.value`, then POST SDP to
    `https://api.openai.com/v1/realtime/calls` with `Authorization: Bearer ek_...`.
    """
    voice = req.voice if req else None
    model = req.model if req else None
    try:
        return await asyncio.to_thread(
            create_realtime_session,
            voice=voice,
            model=model,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("realtime session creation failed")
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post(
    "/v1/recommend/from-conversation",
    response_model=ConversationRecommendResponse,
    tags=["recommend"],
    summary="Recommend from conversation",
    responses={
        429: {
            "description": "Recommend capacity full — retry after Retry-After seconds",
            "headers": {
                "Retry-After": {
                    "description": "Seconds to wait before retrying",
                    "schema": {"type": "integer"},
                }
            },
        },
        503: {"description": "Catalog not ready"},
        500: {"description": "Recommend pipeline failed"},
    },
)
async def recommend_from_conversation_route(
    req: ConversationRecommendRequest,
) -> ConversationRecommendResponse:
    """LLM-filter the conversation, then FashionSigLIP + VTO visual retrieval.

    Provide at least one of `messages` or `conversation_text`.
    Host admits at most `MAX_IN_FLIGHT_RECOMMEND` concurrent calls (cross-worker);
    excess requests receive `429` with `Retry-After`.
    """
    cat = _get_catalog()
    enc = _get_encoder()
    with recommend_slot() as lease_id:
        if lease_id is None:
            raise HTTPException(
                status_code=429,
                detail="Recommend capacity full; retry shortly",
                headers={"Retry-After": "2"},
            )
        try:
            result = await asyncio.to_thread(
                recommend_from_conversation,
                cat,
                messages=req.messages,
                conversation_text=req.conversation_text,
                encoder=enc,
            )
            return ConversationRecommendResponse(**result)
        except Exception as exc:  # noqa: BLE001
            logger.exception("recommend_from_conversation failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    page = FRONTEND_OUT / "index.html"
    if not page.exists():
        raise HTTPException(
            status_code=404,
            detail="frontend/out missing — run ./scripts/build_frontend.sh",
        )
    return FileResponse(page)


@app.get("/{asset_path:path}", include_in_schema=False)
def frontend_asset(asset_path: str) -> FileResponse:
    """Serve Next export files (favicon, etc.). `/_next` is mounted below when present."""
    if asset_path.startswith("v1/") or asset_path in {
        "health",
        "docs",
        "openapi.json",
        "redoc",
    }:
        raise HTTPException(status_code=404, detail="Not found")
    if not FRONTEND_OUT.exists():
        raise HTTPException(status_code=404, detail="frontend/out missing")
    candidate = (FRONTEND_OUT / asset_path).resolve()
    try:
        candidate.relative_to(FRONTEND_OUT.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Not found") from exc
    if candidate.is_file():
        return FileResponse(candidate)
    raise HTTPException(status_code=404, detail="Not found")


if (FRONTEND_OUT / "_next").exists():
    app.mount(
        "/_next",
        StaticFiles(directory=FRONTEND_OUT / "_next"),
        name="next_static",
    )
