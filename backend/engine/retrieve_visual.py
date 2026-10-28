from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from backend import config
from backend.engine.catalog import CatalogIndex
from backend.engine.eligibility import Constraints
from backend.engine.retrieve_index import candidate_rows, product_for_row, search_faiss_ip
from backend.engine.visual_encoder import VisualEncoder, get_encoder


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


def retrieve_visual(
    catalog: CatalogIndex,
    visual_description: str,
    constraints: Constraints,
    top_k: int | None = None,
    encoder: VisualEncoder | None = None,
) -> list[ScoredProduct]:
    """Visual similarity over the eligible pool only (category index + FAISS IP)."""
    if catalog.embeddings is None or not catalog.embedding_ids:
        raise RuntimeError("Visual index is not loaded. Run scripts/embed_images.py first.")

    top_k = top_k or config.RETRIEVE_TOP_K
    encoder = encoder or get_encoder(
        catalog.encoder_name if catalog.encoder_name in config.ENCODER_MODELS else None
    )
    query_vec = encoder.encode_texts([visual_description])[0].astype(np.float32)

    rows = candidate_rows(catalog, constraints)
    if rows.size == 0:
        return []

    hit_rows, scores = search_faiss_ip(catalog.embeddings, query_vec, rows, top_k)

    results: list[ScoredProduct] = []
    for row, score in zip(hit_rows, scores):
        product = product_for_row(catalog, int(row))
        if product is None:
            continue
        boost = _attribute_boost(product, visual_description)
        results.append(ScoredProduct(product=product, score=float(score), attr_boost=boost))

    results.sort(key=lambda r: r.combined, reverse=True)
    return results
