from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from backend.engine.catalog import CatalogIndex
from backend.engine.category_resolver import resolve_to_catalog_categories
from backend.engine.eligibility import Constraints
from backend.engine.session import OutfitItem, SessionState


@dataclass
class ItemPlan:
    item: OutfitItem
    constraints: Constraints
    visual_description: str


def _item_constraints(
    session: SessionState,
    item: OutfitItem,
    catalog: CatalogIndex,
) -> Constraints:
    # Known garment → exact catalog identity only (ignore overly broad LLM unions)
    if item.status == "known" and item.garment:
        garment_value = str(item.garment)
        candidates = None
        explicit = None
    else:
        garment_value = item.garment if item.status == "known" else None
        candidates = list(item.candidates) if item.status == "ambiguous" else None
        explicit = list(item.eligible_categories) if item.eligible_categories else None
    allowed = resolve_to_catalog_categories(
        garment_value=str(garment_value) if garment_value else None,
        candidates=candidates,
        explicit_categories=explicit,
        catalog_index=catalog.category_index,
    )
    # Sync resolved categories onto item for snapshot clarity
    if allowed is not None:
        item.eligible_categories = list(allowed)

    return Constraints(
        audience=session.scalar("audience"),
        budget_max=None,  # total budget enforced at combination level
        brand=session.scalar("brand"),
        exclude_ids=list(session.excluded_ids),
        require_apparel=True,
        allowed_categories=allowed,
        garment_filter_active=allowed is not None,
    )


def _item_color_for_retrieval(session: SessionState, item: OutfitItem) -> Optional[str]:
    """
    Prefer item-scoped color. Use session color only when color is not delegated
    and the item has no color of its own (session-wide explicit preference).
    """
    if item.color:
        return str(item.color)
    if "color" in (session.delegated_slots or []):
        return None
    session_color = session.scalar("color")
    if session_color and session.delegated_scope == "outfit":
        # Outfit-level palette: leave per-item color to the combination judge
        return None
    return str(session_color) if session_color else None


def _item_visual_description(session: SessionState, item: OutfitItem) -> str:
    parts: list[str] = []
    audience = session.scalar("audience")
    if audience:
        parts.append(str(audience))
    color = _item_color_for_retrieval(session, item)
    if color:
        parts.append(str(color))
    if item.status == "ambiguous" and item.candidates:
        parts.append(str(item.candidates[0]))
    elif item.garment:
        parts.append(str(item.garment))
    style = item.style
    if style:
        parts.append(str(style))
    occasion = session.scalar("occasion")
    if occasion:
        parts.append(f"for {occasion}")
    notes = session.scalar("visual_notes")
    if notes:
        parts.append(str(notes))
    role = item.role
    if role and role not in {"item"}:
        parts.append(f"({role})")
    return " ".join(parts).strip() or "clothing"


def build_item_plans(session: SessionState, catalog: CatalogIndex) -> list[ItemPlan]:
    plans: list[ItemPlan] = []
    for item in session.outfit_items:
        plans.append(
            ItemPlan(
                item=item,
                constraints=_item_constraints(session, item, catalog),
                visual_description=_item_visual_description(session, item),
            )
        )
    return plans


def total_budget(session: SessionState) -> Optional[float]:
    return session.scalar("budget_max")
