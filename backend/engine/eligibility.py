from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from backend.engine.catalog import CatalogIndex, Product
from backend.engine.category_resolver import product_matches_categories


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


_MALE_GENDERS = frozenset({"male", "men", "man", "boys", "boy", "mens"})
_FEMALE_GENDERS = frozenset({"female", "women", "woman", "girls", "girl", "womens"})
_MALE_AUDIENCE = frozenset({"men", "mens", "menswear", "male", "boys", "boy"})
_FEMALE_AUDIENCE = frozenset({"women", "womens", "womenswear", "female", "girls", "girl"})


def _gender_compatible(product: Product, audience: str) -> tuple[bool, str]:
    """
    Reject only when catalog gender/audience is known and conflicts.
    Empty gender stays eligible.
    """
    aud = (audience or "").strip().lower()
    want_men = aud in {"menswear", "men", "mens", "male"}
    want_women = aud in {"womenswear", "women", "womens", "female"}
    if not want_men and not want_women:
        return True, "ok"

    g = (product.gender or "").strip().lower()
    pa = (product.audience or "").strip().lower()

    if want_men:
        if g in _FEMALE_GENDERS or pa in _FEMALE_AUDIENCE:
            return False, "gender_mismatch_menswear"
        return True, "ok"
    if want_women:
        if g in _MALE_GENDERS or pa in _MALE_AUDIENCE:
            return False, "gender_mismatch_womenswear"
        return True, "ok"
    return True, "ok"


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
        gender_ok, gender_reason = _gender_compatible(product, audience)
        if not gender_ok:
            return False, gender_reason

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
    """Count products passing hard constraints."""
    if isinstance(catalog_products, CatalogIndex):
        catalog = catalog_products
        if getattr(catalog, "backend", "local") == "vto":
            from backend.engine import vto_products

            if constraints.garment_filter_active:
                allowed = list(constraints.allowed_categories or [])
                if not allowed:
                    return 0
                return vto_products.count_products_by_category_names(allowed)
            return int(catalog.product_count_hint or 0)
        return sum(1 for p in catalog.products if is_eligible(p, constraints)[0])
    return sum(1 for p in catalog_products if is_eligible(p, constraints)[0])
