"""Validate source product types before promoting them into searchable category vocabulary.

This is catalog-data validation — not a shopper-language alias dictionary.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional

# Apparel types we accept into Fitting Room searchable vocabulary after
# membership checks. Source labels outside this set stay in sourceProductType only.
VALIDATED_CATEGORY_ALLOWLIST = frozenset(
    {
        "Panjabi",
        "Saree",
        "Shirt",
        "Salwar Kameez",
        "Dress",
        "Polo Shirt",
        "Kurta",
        "T-Shirt",
        "Pants",
        "Skirt",
        "Lungi",
        "Scarf",
        "Tunic",
        "Kameez",
        "Top",
        "Sweater",
        "Jeans",
        "Trousers",
        "Dupatta",
        "Blouse",
        "Shorts",
        "Jacket",
        "Denim Jacket",
        "Hoodie",
        "Coat",
        "Waistcoat",
        "Kaftan",
        "Pyjamas",
        "Leggings",
        "Churidar",
        "Salwar",
        "Joggers",
        "Chinos",
        "Sherwani",
        "Fatua",  # only if sourceProductType itself is Fatua; usually mapped via type
    }
)

# Never promote these into searchable catalog categories.
BLOCKED_SOURCE_TYPES = frozenset(
    {
        "Unclassified",
        "Underwear",
        "Ring",
        "Hosiery",
        "Tupi",
        "Nima",
        "Nightwear",
        "Coaty",
        "Ghagra Choli",  # keep out of Stage A vocab until image-reviewed at scale
        "Waistcoats & Hoodies",
    }
)

_NORMALIZE_RE = re.compile(r"[^a-z0-9]+")


def _norm(text: str) -> str:
    return _NORMALIZE_RE.sub("", (text or "").strip().lower())


@dataclass
class CategoryValidation:
    source_product_type: str
    category: str  # empty if not promoted
    validated: bool
    reason: str


def validate_category_label(
    *,
    source_product_type: str,
    title: str = "",
    category_path: str = "",
    source_category: str = "",
) -> CategoryValidation:
    """Decide whether sourceProductType may become Fitting Room `category`."""
    raw = (source_product_type or "").strip()
    if not raw:
        return CategoryValidation("", "", False, "empty_source_type")
    if raw in BLOCKED_SOURCE_TYPES:
        return CategoryValidation(raw, "", False, "blocked_source_type")
    if raw not in VALIDATED_CATEGORY_ALLOWLIST:
        return CategoryValidation(raw, "", False, "not_in_allowlist")

    # Membership consistency: title or path should not strongly contradict type.
    blob = f"{title} {category_path} {source_category}".lower()
    # Soft contradictions only — e.g. type Shirt but path says saree
    contradictions = {
        "Saree": ("shirt", "panjabi", "polo"),
        "Panjabi": ("saree", "jeans"),
        "Shirt": ("saree", "salwar"),
        "Salwar Kameez": ("panjabi", "polo shirt"),
    }
    for token in contradictions.get(raw, ()):
        if token in blob and _norm(raw) not in _norm(blob):
            # Only flag if the contradicting garment word appears and type word does not
            type_tokens = raw.lower().split()
            if not any(t in blob for t in type_tokens):
                return CategoryValidation(raw, "", False, f"metadata_contradiction:{token}")

    return CategoryValidation(raw, raw, True, "ok")


def searchable_categories(products: Iterable[dict]) -> set[str]:
    """Categories present on products that were validated at import time."""
    out: set[str] = set()
    for p in products:
        if p.get("categoryValidated") is False:
            continue
        cat = (p.get("category") or "").strip()
        if cat:
            out.add(cat)
    return out


def resolve_age_from_audience(
    *,
    audience: Optional[str],
    title: str = "",
    category: str = "",
    title_age_signal,
) -> str:
    """Kids audience → child. Missing audience → unknown (never silent adult).

    `title_age_signal` is catalog.age_signal (injected to avoid circular imports in tests).
    Gender must not be passed here — keep audience and gender independent.
    """
    aud = (audience or "").strip().lower()
    if aud in {"kids", "kid", "children", "child"}:
        return "child"
    # Explicit Men/Women still leave age unknown unless title proves child.
    return title_age_signal(title, category)
