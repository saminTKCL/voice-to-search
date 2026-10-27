from __future__ import annotations

import re
from typing import Iterable, Optional


def normalize_category_key(text: str) -> str:
    """Canonical key for exact category identity — never substring-of-another-category."""
    s = (text or "").strip().lower()
    s = s.replace("&", " and ")
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s


def build_category_index(categories: Iterable[str]) -> dict[str, str]:
    """Map normalized key → canonical catalog category string."""
    index: dict[str, str] = {}
    for cat in categories:
        if not cat or not str(cat).strip():
            continue
        key = normalize_category_key(str(cat))
        if key and key not in index:
            index[key] = str(cat).strip()
    return index


def resolve_to_catalog_categories(
    *,
    garment_value: Optional[str],
    candidates: Optional[list],
    explicit_categories: Optional[list] = None,
    catalog_index: dict[str, str],
) -> Optional[list[str]]:
    """
    Map interpreted garment meaning onto supported catalog category labels.

    Uses exact normalized identity against the catalog vocabulary
    (T-Shirt ≠ Shirt ≠ Polo Shirt). Returns:
      - None: no garment filter (unknown intent)
      - []: intent stated but maps to no catalog category
      - [canonical, ...]: enforceable catalog category set
    """
    names: list[str] = []
    if explicit_categories:
        names.extend(str(x) for x in explicit_categories if x)
    if garment_value:
        names.append(str(garment_value))
    if candidates:
        names.extend(str(x) for x in candidates if x)

    if not names:
        return None

    resolved: list[str] = []
    seen: set[str] = set()
    for name in names:
        key = normalize_category_key(name)
        if not key:
            continue
        canonical = catalog_index.get(key)
        if canonical and canonical not in seen:
            resolved.append(canonical)
            seen.add(canonical)
    return resolved


def product_matches_categories(*, category: str, allowed: list[str]) -> bool:
    """Catalog-fact check: product.category must exactly match an allowed canonical label."""
    if not allowed:
        return False
    cat = (category or "").strip()
    if not cat:
        # Missing category cannot verify a hard garment constraint
        return False
    cat_key = normalize_category_key(cat)
    allowed_keys = {normalize_category_key(c) for c in allowed}
    return cat_key in allowed_keys
