from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from backend import config
from backend.engine.catalog import CatalogIndex
from backend.engine.eligibility import Constraints, is_eligible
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
    """Visual similarity over the eligible pool only."""
    if catalog.embeddings is None or not catalog.embedding_ids:
        raise RuntimeError("Visual index is not loaded. Run scripts/embed_images.py first.")

    top_k = top_k or config.RETRIEVE_TOP_K
    encoder = encoder or get_encoder(
        catalog.encoder_name if catalog.encoder_name in config.ENCODER_MODELS else None
    )
    query_vec = encoder.encode_texts([visual_description])[0].astype(np.float32)

    # Eligible-first: only score products that pass catalog hard constraints
    eligible_indices: list[int] = []
    for i, pid in enumerate(catalog.embedding_ids):
        product = catalog.get(pid)
        if product is None:
            continue
        ok, _ = is_eligible(product, constraints)
        if ok:
            eligible_indices.append(i)

    if not eligible_indices:
        return []

    emb = catalog.embeddings[eligible_indices]
    scores = emb @ query_vec
    order = np.argsort(-scores)

    results: list[ScoredProduct] = []
    for rank_i in order[:top_k]:
        emb_i = eligible_indices[int(rank_i)]
        pid = catalog.embedding_ids[emb_i]
        product = catalog.get(pid)
        if product is None:
            continue
        score = float(scores[int(rank_i)])
        boost = _attribute_boost(product, visual_description)
        results.append(ScoredProduct(product=product, score=score, attr_boost=boost))

    results.sort(key=lambda r: r.combined, reverse=True)
    return results
