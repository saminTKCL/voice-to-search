from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from backend import config
from backend.engine.catalog import CatalogIndex, is_shoppable_listing
from backend.engine.category_resolver import normalize_category_key
from backend.engine.eligibility import Constraints, is_eligible
from backend.engine.visual_encoder import VisualEncoder, get_encoder

logger = logging.getLogger(__name__)


@dataclass
class ScoredProduct:
    product: object
    score: float
    attr_boost: float = 0.0

    @property
    def combined(self) -> float:
        return self.score + self.attr_boost


def _attribute_boost(product, visual_description: str) -> float:
    if not getattr(product, "visual_attributes", None):
        return 0.0
    text = visual_description.lower()
    boost = 0.0
    attrs = product.visual_attributes or {}
    conf = product.confidence or {}
    color = str(attrs.get("color") or "").lower()
    if color and color in text and conf.get("color", 0.5) >= 0.6:
        boost += 0.03
    pattern = str(attrs.get("pattern") or "").lower()
    if pattern and pattern in text and conf.get("pattern", 0.5) >= 0.6:
        boost += 0.02
    formality = str(attrs.get("formality") or "").lower()
    if formality:
        if formality in text and conf.get("formality", 0.5) >= 0.5:
            boost += 0.02
        if "not too formal" in text or "casual" in text or "simple" in text:
            if formality in {"casual", "smart casual", "relaxed"}:
                boost += 0.02
            if formality in {"formal", "black tie", "festive"}:
                boost -= 0.02
    return boost


def _category_ids_for_constraints(catalog: CatalogIndex, constraints: Constraints) -> list[str] | None:
    """
    Map allowed category labels → VTO category UUIDs.
    None = no garment filter (search all).
    [] = garment filter active but unmapped / empty → no results.
    """
    if not constraints.garment_filter_active:
        return None
    allowed = list(constraints.allowed_categories or [])
    if not allowed:
        return []
    ids: list[str] = []
    seen: set[str] = set()
    for name in allowed:
        cid = catalog.category_id_by_name.get(name) or catalog.category_id_by_name.get(
            str(name).casefold()
        )
        if not cid:
            # Try category_index canonical then id map
            canon = catalog.category_index.get(normalize_category_key(str(name)))
            if canon:
                cid = catalog.category_id_by_name.get(canon) or catalog.category_id_by_name.get(
                    str(canon).casefold()
                )
        if cid and cid not in seen:
            seen.add(cid)
            ids.append(cid)
    return ids


def _retrieve_vto(
    catalog: CatalogIndex,
    visual_description: str,
    constraints: Constraints,
    top_k: int,
    encoder: VisualEncoder,
) -> list[ScoredProduct]:
    from backend.engine import vto_embed, vto_products

    cat_ids = _category_ids_for_constraints(catalog, constraints)
    if cat_ids is not None and len(cat_ids) == 0:
        return []

    query_vec = encoder.encode_texts([visual_description])[0].astype(np.float32)
    fetch_n = min(200, max(top_k * 3, top_k))
    hits = vto_embed.ann_search(query_vec, category_ids=cat_ids, limit=fetch_n)
    if not hits:
        # If category filter was too tight, do not broaden silently
        return []

    # Dedupe by product_id keeping best similarity
    best: dict[str, dict] = {}
    for h in hits:
        pid = h["product_id"]
        prev = best.get(pid)
        if prev is None or float(h["similarity"]) > float(prev["similarity"]):
            best[pid] = h
    ordered = sorted(best.values(), key=lambda r: float(r["similarity"]), reverse=True)[
        : max(fetch_n, top_k)
    ]
    image_by_product = {
        h["product_id"]: (h.get("source_url") or "") for h in ordered if h.get("source_url")
    }
    products = vto_products.hydrate_products(
        [h["product_id"] for h in ordered],
        image_by_product=image_by_product,
    )
    catalog.remember_products(products)
    score_by_id = {h["product_id"].lower(): float(h["similarity"]) for h in ordered}

    results: list[ScoredProduct] = []
    for product in products:
        if not is_shoppable_listing(getattr(product, "title", "") or ""):
            continue
        ok, _reason = is_eligible(product, constraints)
        if not ok:
            continue
        score = score_by_id.get(product.product_id.lower(), 0.0)
        boost = _attribute_boost(product, visual_description)
        results.append(ScoredProduct(product=product, score=score, attr_boost=boost))

    results.sort(key=lambda r: r.combined, reverse=True)
    return results[:top_k]


def retrieve_visual(
    catalog: CatalogIndex,
    visual_description: str,
    constraints: Constraints,
    top_k: int | None = None,
    encoder: VisualEncoder | None = None,
) -> list[ScoredProduct]:
    """Visual similarity via live VTO Postgres ANN + SQL Server hydrate (read-only)."""
    top_k = top_k or config.RETRIEVE_TOP_K
    encoder = encoder or get_encoder(
        catalog.encoder_name if catalog.encoder_name in config.ENCODER_MODELS else None
    )

    if getattr(catalog, "backend", None) != "vto":
        raise RuntimeError(
            "Local demo catalog is disabled. Runtime retrieve requires catalog.backend='vto'."
        )
    return _retrieve_vto(catalog, visual_description, constraints, top_k, encoder)
