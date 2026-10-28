from __future__ import annotations

import unicodedata
from typing import Any, Iterable, Optional


def normalize_category_key(text: str) -> str:
    """Canonical key for exact category identity — never substring-of-another-category.

    Unicode-safe: NFKC + casefold; keep letters, marks (e.g. Bengali vowel signs),
    and numbers. Punctuation/spaces are dropped.
    """
    s = unicodedata.normalize("NFKC", text or "").casefold()
    s = s.replace("&", " and ")
    return "".join(c for c in s if unicodedata.category(c)[0] in {"L", "M", "N"})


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


def equivalent_categories_from_relationships(
    relationships: Optional[list[Any]],
    *,
    catalog_categories: Iterable[str],
    catalog_index: Optional[dict[str, str]] = None,
) -> list[str]:
    """
    Catalog labels proposed as relationship=equivalent by understand.

    Only exact catalog vocabulary (or normalize hit). Never treats substitute
    as auto-search equivalent.
    """
    present = {str(c).strip() for c in (catalog_categories or []) if c and str(c).strip()}
    if not present:
        return []
    index = catalog_index or build_category_index(present)
    out: list[str] = []
    seen: set[str] = set()
    for row in relationships or []:
        if not isinstance(row, dict):
            continue
        rel = str(row.get("relationship") or "").strip().lower()
        if rel != "equivalent":
            continue
        label = str(row.get("catalog_label") or "").strip()
        if not label:
            continue
        canonical = label if label in present else index.get(normalize_category_key(label))
        if canonical and canonical not in seen:
            out.append(canonical)
            seen.add(canonical)
    return out
