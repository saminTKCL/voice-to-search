"""
Product-backed semantic relationship verification.

LLM may propose equivalent|substitute|complement|related|unrelated.
Backend validates substitute/equivalent with catalog membership + strong product
judgment against the original request — never roles_compatible / label equality alone.
Complements are add-item ops; they never share the garment-replace path.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from backend.engine.catalog import CatalogIndex
from backend.engine.eligibility import Constraints, count_eligible
from backend.engine.semantic_suggestions import (
    SUBSTITUTE_OK,
    label_was_rejected,
    normalize_relationship,
    register_suggestions,
)
from backend.engine.session import SessionState, SlotValue
from backend.engine.visual_encoder import VisualEncoder

logger = logging.getLogger(__name__)


def verify_substitute_suitability(
    session: SessionState,
    catalog: CatalogIndex,
    proposed_label: str,
    *,
    original_requirement: Optional[str] = None,
    shopper_message: str = "",
    encoder: VisualEncoder | None = None,
    relationship: str = "substitute",
) -> dict[str, Any]:
    """
    Evidence gate for verified substitute/equivalent offers.

    1. Catalog membership + eligible count > 0 under proposed label
    2. Shadow retrieve under proposed label; strong judge vs original requirement
    Eligible-count / role-string match alone is insufficient.
    """
    rel = normalize_relationship(relationship)
    label = str(proposed_label or "").strip()
    original = str(
        original_requirement
        or session.requested_garment
        or session.scalar("garment")
        or ""
    ).strip()

    out: dict[str, Any] = {
        "verified": False,
        "catalog_label": label,
        "relationship": rel,
        "eligible": 0,
        "strong_vs_original": 0,
        "reason": None,
    }

    if rel not in SUBSTITUTE_OK:
        out["reason"] = "not_substitute_relationship"
        return out
    if not label:
        out["reason"] = "empty_label"
        return out
    if label_was_rejected(session, label):
        out["reason"] = "previously_rejected"
        return out
    present = set(getattr(catalog, "categories", None) or [])
    if not present:
        present = set(catalog.category_index.keys()) if catalog.category_index else set()
        present |= {str(getattr(p, "category", "") or "") for p in catalog.products}
    if label not in present and label not in (catalog.category_index or {}):
        out["reason"] = "not_in_catalog"
        return out

    audience = session.scalar("audience")
    c = Constraints(
        audience=str(audience) if audience else None,
        allowed_categories=[label],
        brand=session.scalar("brand"),
        budget_max=session.scalar("budget_max"),
    )
    el = count_eligible(catalog.products, c)
    out["eligible"] = el
    if el <= 0:
        out["reason"] = "no_eligible_products"
        return out

    # Strong product judgment against ORIGINAL requirement (not alt label alone)
    strong = _strong_count_vs_requirement(
        session,
        catalog,
        search_category=label,
        requirement_text=original or label,
        shopper_message=shopper_message,
        encoder=encoder,
    )
    out["strong_vs_original"] = strong
    if strong <= 0:
        out["reason"] = "no_strong_suitability"
        return out

    out["verified"] = True
    out["reason"] = "ok"
    return out


def _strong_count_vs_requirement(
    session: SessionState,
    catalog: CatalogIndex,
    *,
    search_category: str,
    requirement_text: str,
    shopper_message: str,
    encoder: VisualEncoder | None,
) -> int:
    from backend.engine.dialog_policy import build_visual_search_description
    from backend.engine.eligibility import constraints_from_session
    from backend.engine.judge_vision import judge_candidates
    from backend.engine.recovery import _shadow_session
    from backend.engine.retrieve_visual import retrieve_visual

    shadow = _shadow_session(session)
    # Search under proposed category while keeping original request for judge wording
    shadow.slots["garment"] = SlotValue(
        value=search_category, source="assumption", status="known"
    )
    shadow.requested_garment = requirement_text
    shadow.slots["eligible_categories"] = SlotValue(
        value=[search_category], source="assumption", status="known"
    )
    c = constraints_from_session(shadow, catalog)
    c.allowed_categories = [search_category]
    visual = build_visual_search_description(shadow, None)
    if requirement_text and requirement_text.lower() not in (visual or "").lower():
        visual = f"{requirement_text}. {visual or ''}".strip()
    try:
        ranked = retrieve_visual(catalog, visual, c, top_k=6, encoder=encoder)
    except Exception as exc:
        logger.warning("substitute retrieve failed: %s", exc)
        return 0
    if not ranked:
        return 0
    msg = (
        shopper_message
        or f"Shopper requested: {requirement_text}. Assess if these products fulfill that request."
    )
    try:
        judged = judge_candidates(
            ranked[:6],
            session=shadow,
            visual_search_description=visual,
            shopper_message=msg,
            limit=6,
        )
    except Exception as exc:
        logger.warning("substitute judge failed: %s", exc)
        return 0
    return sum(1 for j in judged if (j.fit or "").lower() == "strong")


def gate_substitute_change(
    session: SessionState,
    catalog: CatalogIndex,
    change: dict[str, Any],
    *,
    shopper_message: str = "",
    encoder: VisualEncoder | None = None,
) -> dict[str, Any]:
    """
    Before installing a garment-replace as verified substitute, run evidence gate.
    Complements must not use this replace path.
    """
    if change.get("slot") != "garment" or change.get("operation") != "replace":
        return {"allow": True, "reason": "not_substitute_change"}

    rel = normalize_relationship(change.get("relationship") or "substitute")
    if rel == "complement":
        return {
            "allow": False,
            "reason": "complement_not_replace",
            "suggested_op": "add_item",
        }
    if rel not in SUBSTITUTE_OK and rel != "alternative":
        # related/unrelated: exploratory only, not verified substitute wording
        if rel in {"related", "unrelated"}:
            return {"allow": False, "reason": f"relationship_{rel}_not_verified_substitute"}
        # legacy "alternative" treated as substitute candidate needing evidence
        rel = "substitute"

    label = str(change.get("value") or "")
    evidence = verify_substitute_suitability(
        session,
        catalog,
        label,
        original_requirement=session.requested_garment or session.scalar("garment"),
        shopper_message=shopper_message,
        encoder=encoder,
        relationship=rel if rel in SUBSTITUTE_OK else "substitute",
    )
    if not evidence.get("verified"):
        return {"allow": False, "reason": evidence.get("reason"), "evidence": evidence}
    return {"allow": True, "reason": "ok", "evidence": evidence}


def apply_proposed_relationships(
    session: SessionState,
    catalog: CatalogIndex,
    *,
    shopper_message: str = "",
    encoder: VisualEncoder | None = None,
) -> list[dict[str, Any]]:
    """
    Validate LLM proposed_relationships; mark verified; register suggestions.
    Complements → register as complement suggestions (non-replace).
    """
    results: list[dict[str, Any]] = []
    for row in list(session.last_semantic_relationships or []):
        label = str(row.get("catalog_label") or "")
        rel = normalize_relationship(row.get("relationship"))
        entry = dict(row)
        entry["relationship"] = rel
        if rel in SUBSTITUTE_OK:
            ev = verify_substitute_suitability(
                session,
                catalog,
                label,
                shopper_message=shopper_message,
                encoder=encoder,
                relationship=rel,
            )
            entry["verified"] = bool(ev.get("verified"))
            entry["evidence"] = ev
            if entry["verified"]:
                register_suggestions(
                    session, [label], source="llm", relationship=rel
                )
        elif rel == "complement":
            entry["verified"] = False  # complement is not a substitute claim
            entry["op_hint"] = "add_item"
            register_suggestions(
                session, [label], source="llm", relationship="complement"
            )
        else:
            entry["verified"] = False
            register_suggestions(session, [label], source="llm", relationship=rel)
        results.append(entry)
    session.last_semantic_relationships = results
    return results


def complement_add_change(
    catalog_label: str,
    *,
    item_id: Optional[str] = None,
    role: str = "item",
) -> dict[str, Any]:
    """Build an add-item op for a complement — never garment replace."""
    return {
        "scope": "outfit",
        "slot": "outfit_item",
        "operation": "add",
        "item_id": item_id,
        "role": role,
        "garment": catalog_label,
        "relationship": "complement",
    }
