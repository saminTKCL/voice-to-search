from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from backend.engine.catalog import CatalogIndex, Product
from backend.engine.category_resolver import product_matches_categories, resolve_to_catalog_categories
from backend.engine.session import SessionState


@dataclass
class Constraints:
    audience: Optional[str] = None
    budget_max: Optional[float] = None
    brand: Optional[str] = None
    exclude_ids: list[str] | None = None
    require_apparel: bool = True
    # Canonical catalog category labels to enforce (exact identity)
    allowed_categories: list[str] | None = None
    garment_filter_active: bool = False


def constraints_from_session(
    session: SessionState,
    catalog: CatalogIndex | None = None,
) -> Constraints:
    category_index = catalog.category_index if catalog is not None else {}
    gslot = session.get("garment")

    garment_value = gslot.value if gslot.status == "known" else None
    candidates = None
    if gslot.status == "ambiguous":
        candidates = list(gslot.candidates or [])
    elif session.working_assumption and gslot.status != "known":
        # Search-under-assumption: use assumption as the garment value for resolution
        garment_value = session.working_assumption

    # Prefer known explicit garment; if ambiguous with assumption, assume wins for filter
    if gslot.status == "known" and gslot.value:
        garment_value = gslot.value
        candidates = None
    elif session.working_assumption and gslot.status == "ambiguous":
        garment_value = session.working_assumption
        candidates = None

    # Current garment only — do not recycle stale eligible_categories from a prior ask
    allowed = resolve_to_catalog_categories(
        garment_value=str(garment_value) if garment_value else None,
        candidates=candidates,
        explicit_categories=None,
        catalog_index=category_index,
    )

    # Validated / exploratory cats from THIS turn's availability resolution
    res = session.last_catalog_resolution if isinstance(session.last_catalog_resolution, dict) else {}
    interp = session.search_interpretation if isinstance(session.search_interpretation, dict) else {}
    explore = list(interp.get("catalog_categories") or [])
    if not explore and res.get("can_claim_available"):
        explore = list(res.get("resolved_categories") or res.get("exploratory_categories") or [])

    hard_miss = res.get("status") in {"no_verified_match", "verification_failed"} and not res.get(
        "can_claim_available"
    )
    hard_miss_empty = hard_miss and not (
        res.get("resolved_categories") or res.get("exploratory_categories")
    )

    if allowed is None:
        # No garment intent
        pass
    elif allowed == []:
        # Unmapped garment: use THIS turn's exploratory interpretation when present.
        # Never fall back to a stale eligible_categories slot from a prior ask.
        if explore and not hard_miss_empty:
            allowed = list(explore)
        else:
            allowed = []
    elif explore and not hard_miss_empty:
        # Union exact with exploratory for retrieval; judge still uses requested intent
        merged = list(allowed)
        for c in explore:
            if c not in merged:
                merged.append(c)
        allowed = merged

    if hard_miss_empty and garment_value:
        allowed = []

    return Constraints(
        audience=session.scalar("audience"),
        budget_max=session.scalar("budget_max"),
        brand=session.scalar("brand"),
        exclude_ids=list(session.excluded_ids),
        require_apparel=True,
        allowed_categories=allowed,
        garment_filter_active=allowed is not None,
    )


def is_eligible(product: Product, constraints: Constraints) -> tuple[bool, str]:
    if constraints.exclude_ids and product.product_id in constraints.exclude_ids:
        return False, "excluded"

    if constraints.budget_max is not None:
        if product.price is None:
            return False, "missing_price"
        if product.price > constraints.budget_max:
            return False, "over_budget"

    if constraints.brand:
        if constraints.brand.lower() not in (product.brand_name or "").lower():
            return False, "brand_mismatch"

    audience = (constraints.audience or "").lower()
    if audience in {"kids", "child", "children"}:
        if product.age != "child":
            return False, "not_verified_child"
    elif audience in {"menswear", "womenswear", "adult", "men", "women", "mens", "womens"}:
        if product.age == "child":
            return False, "child_for_adult"

    if constraints.require_apparel and product.accessory:
        return False, "accessory"

    if constraints.garment_filter_active:
        allowed = constraints.allowed_categories or []
        if not allowed:
            return False, "garment_unmapped"
        if not product_matches_categories(category=product.category, allowed=allowed):
            return False, "garment_mismatch"

    return True, "ok"


def filter_products(
    products: list[Product],
    constraints: Constraints,
) -> list[Product]:
    return [p for p in products if is_eligible(p, constraints)[0]]


def count_eligible(
    catalog_products: list[Product] | CatalogIndex,
    constraints: Constraints,
) -> int:
    """
    Count products passing hard constraints.
    Prefer CatalogIndex inverted-index path when embeddings are loaded.
    """
    if isinstance(catalog_products, CatalogIndex):
        catalog = catalog_products
        if catalog.embeddings is not None and catalog.all_embedding_rows is not None:
            from backend.engine.retrieve_index import count_candidate_rows

            return count_candidate_rows(catalog, constraints)
        return sum(1 for p in catalog.products if is_eligible(p, constraints)[0])
    return sum(1 for p in catalog_products if is_eligible(p, constraints)[0])
