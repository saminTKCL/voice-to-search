from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

from backend import config
from backend.engine import feedback_store
from backend.engine.catalog import CatalogIndex
from backend.engine.session import SessionState


def catalog_version_fingerprint(catalog: CatalogIndex) -> str:
    parts = [
        catalog.encoder_name or "",
        str(len(catalog.embedding_ids or [])),
        str(len(catalog)),
    ]
    try:
        mtime = Path(config.MANIFEST_PATH).stat().st_mtime_ns
        parts.append(str(mtime))
    except OSError:
        pass
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def truncated_state_snapshot(session: SessionState) -> dict[str, Any]:
    snap = session.snapshot()
    # Privacy: omit chat history
    return {
        "occasion": snap.get("occasion"),
        "audience": snap.get("audience"),
        "garment": snap.get("garment"),
        "color": snap.get("color"),
        "style": snap.get("style"),
        "budget_max": snap.get("budget_max"),
        "brand": snap.get("brand"),
        "visual_notes": snap.get("visual_notes"),
        "language": snap.get("language"),
        "recommendation_mode": snap.get("recommendation_mode"),
        "outfit_items": snap.get("outfit_items"),
        "excluded_ids": snap.get("excluded_ids"),
        "shown_ids": snap.get("shown_ids"),
        "state_version": snap.get("state_version"),
    }


def model_versions(catalog: CatalogIndex) -> dict[str, str]:
    return {
        "retrieval": catalog.encoder_name or config.VISUAL_ENCODER,
        "product_judge": config.PRODUCT_JUDGE_VERSION,
        "outfit_judge": config.OUTFIT_JUDGE_VERSION,
        "app_version": config.APP_VERSION,
    }


def log_recommendation(
    *,
    recommendation_id: str,
    session: SessionState,
    catalog: CatalogIndex,
    action: str,
    visual_search_description: Optional[str],
    failure_stage: Optional[str],
    products: list[dict[str, Any]],
    outfits: list[dict[str, Any]],
    considered: Optional[list[dict[str, Any]]] = None,
) -> None:
    """
    Persist event + exposures.
    `considered` items: {product_id, retrieval_score?, product_judge_fit?, role?, item_id?}
    Returned products marked returned+selected; considered-only stay considered.
    """
    feedback_store.init_db()
    feedback_store.insert_recommendation_event(
        recommendation_id=recommendation_id,
        session_id=session.session_id,
        state_version=session.state_version,
        action=action,
        recommendation_mode=session.recommendation_mode,
        state_snapshot=truncated_state_snapshot(session),
        visual_search_description=visual_search_description,
        failure_stage=failure_stage,
        model_versions=model_versions(catalog),
        catalog_version=catalog_version_fingerprint(catalog),
    )

    returned_ids = {p.get("productId") for p in products if p.get("productId")}
    outfit_fit_by_product: dict[str, str] = {}
    for o in outfits or []:
        fit = o.get("compatibility") and "strong"  # soft marker if complete
        for it in o.get("items") or []:
            pid = it.get("productId")
            if pid:
                outfit_fit_by_product[pid] = o.get("completeness") or ""

    for row in considered or []:
        pid = row.get("product_id") or row.get("productId")
        if not pid:
            continue
        feedback_store.upsert_exposure(
            recommendation_id=recommendation_id,
            product_id=str(pid),
            outfit_id=row.get("outfit_id"),
            item_id=row.get("item_id"),
            role=row.get("role"),
            display_rank=row.get("display_rank"),
            retrieval_score=row.get("retrieval_score"),
            product_judge_fit=row.get("product_judge_fit"),
            outfit_judge_fit=row.get("outfit_judge_fit"),
            considered=True,
            selected=bool(row.get("selected")),
            returned=False,
        )

    for rank, p in enumerate(products):
        pid = p.get("productId")
        if not pid:
            continue
        feedback_store.upsert_exposure(
            recommendation_id=recommendation_id,
            product_id=str(pid),
            outfit_id=p.get("outfitId"),
            item_id=p.get("item_id"),
            role=p.get("role"),
            display_rank=rank,
            retrieval_score=p.get("retrieval_score"),
            product_judge_fit=p.get("product_judge_fit") or "strong",
            outfit_judge_fit=outfit_fit_by_product.get(str(pid)),
            considered=True,
            selected=True,
            returned=True,
            displayed=False,
        )
