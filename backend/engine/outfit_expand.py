from __future__ import annotations

import logging
from typing import Any, Optional

from backend.engine.session import OutfitItem, SessionState

logger = logging.getLogger(__name__)

_TOP_ROLES = {"top", "shirt", "upper", "blouse"}
_BOTTOM_ROLES = {"bottom", "pants", "trousers", "lower"}


def expand_outfit_from_single_item(
    session: SessionState,
    *,
    mode_before: str,
    shown_ids_before: list[str],
    updates: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    When expanding single_item → outfit, seed outfit_items and attach
    previously displayed products as anchor_candidate_ids (not likes).
    """
    result: dict[str, Any] = {"expanded": False, "seeded": False, "anchored": False}
    entering_outfit = (
        session.recommendation_mode == "outfit"
        or any(
            isinstance(u, dict)
            and u.get("slot") == "recommendation_mode"
            and str(u.get("value") or "").lower() == "outfit"
            for u in updates
        )
    )
    if not entering_outfit and not session.outfit_items:
        return result

    if mode_before == "outfit" and session.outfit_items:
        # Still attach anchors to matching top if missing
        if shown_ids_before:
            result["anchored"] = _attach_anchors_to_top(session, shown_ids_before)
        return result

    result["expanded"] = mode_before != "outfit" and session.recommendation_mode == "outfit"

    if not session.outfit_items:
        seeded = _seed_items_from_session(session, updates)
        result["seeded"] = seeded
        if seeded:
            session.recommendation_mode = "outfit"

    if shown_ids_before and session.outfit_items:
        result["anchored"] = _attach_anchors_to_top(session, shown_ids_before)

    return result


def _seed_items_from_session(session: SessionState, updates: list[dict[str, Any]]) -> bool:
    garment = session.scalar("garment")
    if not garment and session.get("garment").status != "known":
        # Try to infer second role from updates mentioning pants/trousers
        pass

    top_garment = garment
    bottom_garment: Optional[str] = None
    for u in updates:
        if not isinstance(u, dict):
            continue
        if u.get("slot") == "outfit_items" and isinstance(u.get("value"), list):
            return False  # LLM already provided items (applied)
        g = u.get("garment") or (u.get("value") if u.get("slot") == "garment" else None)
        role = str(u.get("role") or "").lower()
        text = " ".join(
            str(x) for x in (u.get("garment"), u.get("value"), u.get("role"), role) if x
        ).lower()
        if any(k in text for k in ("pant", "trouser", "bottom")) or role in _BOTTOM_ROLES:
            bottom_garment = str(g) if g and str(g).lower() not in {"pants", "pant", "trousers"} else "Trousers"
        if role in _TOP_ROLES and g:
            top_garment = str(g)

    if not top_garment and not bottom_garment:
        # Infer pants request from history of wanting bottoms alongside shirt
        if session.recommendation_mode == "outfit" or any(
            isinstance(u, dict) and u.get("slot") == "recommendation_mode" for u in updates
        ):
            top_garment = top_garment or session.scalar("garment")
            bottom_garment = "Trousers"
        else:
            return False

    if not top_garment:
        top_garment = session.scalar("garment") or "Shirt"
    if not bottom_garment:
        bottom_garment = "Trousers"

    if not session.item_counter:
        session.item_counter = 0
    items = [
        OutfitItem(
            item_id="item_1",
            role="top",
            garment=str(top_garment),
            status="known",
            source="inferred",
            style=session.scalar("style"),
            # Do not cascade session color onto both items at seed time
            color=None,
        ),
        OutfitItem(
            item_id="item_2",
            role="bottom",
            garment=str(bottom_garment),
            status="known",
            source="inferred",
            color=None,
        ),
    ]
    session.item_counter = max(session.item_counter, 2)
    session.outfit_items = items
    session.recommendation_mode = "outfit"
    logger.info("Seeded outfit_items from single-item context: %s + %s", top_garment, bottom_garment)
    return True


def _attach_anchors_to_top(session: SessionState, shown_ids: list[str]) -> bool:
    if not shown_ids:
        return False
    top = None
    for it in session.outfit_items:
        role = (it.role or "").lower()
        g = (it.garment or "").lower()
        if role in _TOP_ROLES or "shirt" in g or role == "top":
            top = it
            break
    if top is None and session.outfit_items:
        top = session.outfit_items[0]
    if top is None:
        return False
    existing = list(top.anchor_candidate_ids or [])
    for pid in shown_ids:
        if pid and pid not in existing:
            existing.append(pid)
    top.anchor_candidate_ids = existing
    return bool(existing)


def apply_scoped_color_update(
    session: SessionState,
    updates: list[dict[str, Any]],
    pending_before: Optional[Any],
) -> list[dict[str, Any]]:
    """
    Rewrite session-level color updates to item-scoped when pending targets
    a single outfit item. Explicit session/outfit color remains allowed.
    Does not invent colors under delegation.
    """
    if not session.outfit_items:
        return updates
    target_item_id = None
    if pending_before is not None and getattr(pending_before, "slot", None) == "color":
        if getattr(pending_before, "scope", None) == "item" and getattr(pending_before, "item_id", None):
            target_item_id = pending_before.item_id

    out: list[dict[str, Any]] = []
    for u in updates:
        if not isinstance(u, dict):
            out.append(u)
            continue
        if u.get("slot") != "color" or u.get("operation") not in {"add", "replace"}:
            out.append(u)
            continue
        if u.get("item_id"):
            session.clear_delegation_for_slots(["color"])
            out.append(u)
            continue
        if target_item_id:
            out.append(
                {
                    "slot": "outfit_item",
                    "operation": "replace",
                    "item_id": target_item_id,
                    "color": u.get("value"),
                    "source": u.get("source") or "explicit",
                }
            )
            session.clear_delegation_for_slots(["color"])
            continue
        # Session-wide or outfit-level explicit color — supersedes delegation
        session.clear_delegation_for_slots(["color"])
        out.append(u)
    return out
