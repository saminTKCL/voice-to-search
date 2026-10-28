#!/usr/bin/env python3
"""Bench eligible count + visual retrieve (category index + FAISS)."""
from __future__ import annotations

import time

from backend.engine.catalog import load_catalog
from backend.engine.eligibility import Constraints, count_eligible
from backend.engine.retrieve_visual import retrieve_visual
from backend.engine.visual_encoder import get_encoder


def main() -> None:
    catalog = load_catalog()
    assert catalog.embeddings is not None
    cats = [c for c in ("Panjabi", "Jeans", "Saree", "Shirt") if c in catalog.by_category]
    if not cats:
        cats = list(catalog.by_category.keys())[:1]
    constraints = Constraints(
        allowed_categories=cats[:1],
        garment_filter_active=True,
        require_apparel=True,
    )
    desc = f"a men's {cats[0].lower()} garment, casual everyday wear"

    # Warm encoder once
    enc = get_encoder(catalog.encoder_name if catalog.encoder_name else None)
    enc.encode_texts([desc])

    t0 = time.perf_counter()
    n = count_eligible(catalog, constraints)
    count_ms = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    ranked = retrieve_visual(catalog, desc, constraints, encoder=enc)
    retrieve_ms = (time.perf_counter() - t1) * 1000

    t2 = time.perf_counter()
    ranked2 = retrieve_visual(catalog, desc, constraints, encoder=enc)
    retrieve_cached_ms = (time.perf_counter() - t2) * 1000

    print(
        f"catalog={len(catalog)} category={cats[:1]} eligible={n} "
        f"count_ms={count_ms:.2f} retrieve_ms={retrieve_ms:.2f} "
        f"retrieve_cached_ms={retrieve_cached_ms:.2f} hits={len(ranked)}"
    )
    if ranked:
        print("top:", ranked[0].product.product_id, f"score={ranked[0].score:.4f}")
    assert len(ranked) == len(ranked2)


if __name__ == "__main__":
    main()
