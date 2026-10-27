from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from backend import config
from backend.engine.catalog import CatalogIndex, Product
from backend.engine.judge_vision import JudgedProduct, judge_candidates
from backend.engine.outfit_plan import ItemPlan
from backend.engine.eligibility import is_eligible
from backend.engine.retrieve_visual import ScoredProduct, retrieve_visual
from backend.engine.session import SessionState
from backend.engine.visual_encoder import VisualEncoder


def _merge_anchor_candidates(
    catalog: CatalogIndex,
    ranked: list[ScoredProduct],
    anchor_ids: list[str],
    constraints,
) -> list[ScoredProduct]:
    """Prepend eligible anchor products so the judge can revalidate them."""
    if not anchor_ids:
        return ranked
    seen = {getattr(sp.product, "product_id", None) for sp in ranked}
    anchors: list[ScoredProduct] = []
    for pid in anchor_ids:
        if not pid or pid in seen:
            continue
        product = catalog.get(pid)
        if product is None:
            continue
        if not is_eligible(product, constraints):
            continue
        anchors.append(ScoredProduct(product=product, score=1.0))
        seen.add(pid)
    if not anchors:
        return ranked
    return anchors + ranked


@dataclass
class ItemCandidates:
    item_id: str
    role: str
    visual_description: str
    retrieved: list[ScoredProduct] = field(default_factory=list)
    judged: list[JudgedProduct] = field(default_factory=list)
    strong: list[JudgedProduct] = field(default_factory=list)
    eligible_count: int = 0
    failure: Optional[str] = None


def retrieve_for_items(
    *,
    catalog: CatalogIndex,
    session: SessionState,
    plans: list[ItemPlan],
    shopper_message: str,
    encoder: VisualEncoder | None = None,
    per_item_top_k: int | None = None,
) -> list[ItemCandidates]:
    """Per-item eligible-first retrieve + product-level strong gate."""
    from backend.engine.eligibility import count_eligible

    out: list[ItemCandidates] = []
    top_k = per_item_top_k or min(config.JUDGE_TOP_K, 8)

    for plan in plans:
        ic = ItemCandidates(
            item_id=plan.item.item_id,
            role=plan.item.role,
            visual_description=plan.visual_description,
        )
        ic.eligible_count = count_eligible(catalog.products, plan.constraints)
        if ic.eligible_count == 0:
            ic.failure = "no_eligible_for_role"
            out.append(ic)
            continue

        ranked = retrieve_visual(
            catalog,
            plan.visual_description,
            plan.constraints,
            top_k=config.RETRIEVE_TOP_K,
            encoder=encoder,
        )
        # Revalidation pool from evidence tiers (not likes / not permanent pins)
        from backend.engine.shopping_goal import ensure_item_evidence

        ev = ensure_item_evidence(plan.item)
        reval_ids = ev.revalidation_ids() or list(plan.item.anchor_candidate_ids or [])
        ranked = _merge_anchor_candidates(
            catalog,
            ranked,
            reval_ids,
            plan.constraints,
        )
        ic.retrieved = ranked
        if not ranked:
            ic.failure = "no_eligible_for_role"
            out.append(ic)
            continue

        judged = judge_candidates(
            ranked[:top_k],
            session=session,
            visual_search_description=plan.visual_description,
            shopper_message=shopper_message,
            limit=top_k,
        )
        ic.judged = judged
        ic.strong = [j for j in judged if (j.fit or "").lower() == "strong"]
        if not ic.strong:
            ic.failure = "all_rejected_by_product_judge"
        out.append(ic)
    return out
