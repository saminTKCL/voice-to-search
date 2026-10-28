from __future__ import annotations

import numpy as np
import pytest

from backend.engine.catalog import CatalogIndex, Product, _build_embedding_row_indexes
from backend.engine.eligibility import Constraints, count_eligible
from backend.engine.retrieve_index import (
    candidate_rows,
    numpy_topk_ip,
    search_faiss_ip,
)


def _prod(pid: str, category: str, row: int, age: str = "adult", price: float = 100.0) -> Product:
    p = Product(
        product_id=pid,
        title=f"{category} {pid}",
        brand_name="T",
        category=category,
        price_raw=str(price),
        price=price,
        currency="BDT",
        image_urls=[],
        url="",
        age=age,
        embedding_index=row,
    )
    return p


def _catalog_with_emb(products: list[Product], dim: int = 8) -> CatalogIndex:
    n = len(products)
    rng = np.random.default_rng(0)
    emb = rng.standard_normal((n, dim), dtype=np.float32)
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    for i, p in enumerate(products):
        p.embedding_index = i
    by_category, by_age, all_rows = _build_embedding_row_indexes(products, emb)
    ids = [p.product_id for p in products]
    return CatalogIndex(
        products=products,
        by_id={p.product_id: p for p in products},
        embeddings=emb,
        embedding_ids=ids,
        encoder_name="test",
        intelligence_count=0,
        category_index={},
        categories=sorted({p.category for p in products}),
        by_category=by_category,
        by_age=by_age,
        all_embedding_rows=all_rows,
    )


def test_by_category_index_membership():
    products = [
        _prod("a", "Panjabi", 0),
        _prod("b", "Panjabi", 1),
        _prod("c", "Jeans", 2),
        _prod("d", "Saree", 3, age="child"),
    ]
    cat = _catalog_with_emb(products)
    assert set(cat.by_category["Panjabi"].tolist()) == {0, 1}
    assert set(cat.by_category["Jeans"].tolist()) == {2}
    assert 3 in set(cat.by_age["child"].tolist())
    assert 0 in set(cat.by_age["non_child"].tolist())


def test_candidate_rows_respects_category_and_age():
    products = [
        _prod("a", "Panjabi", 0),
        _prod("b", "Panjabi", 1, age="child"),
        _prod("c", "Jeans", 2),
    ]
    cat = _catalog_with_emb(products)
    c = Constraints(
        allowed_categories=["Panjabi"],
        garment_filter_active=True,
        audience="menswear",
        require_apparel=True,
    )
    rows = candidate_rows(cat, c)
    assert set(rows.tolist()) == {0}  # child panjabi excluded for menswear
    assert count_eligible(cat, c) == 1


def test_faiss_numpy_topk_parity():
    products = [_prod(f"p{i}", "Panjabi" if i < 5 else "Jeans", i) for i in range(12)]
    cat = _catalog_with_emb(products, dim=16)
    rows = candidate_rows(
        cat,
        Constraints(allowed_categories=["Panjabi"], garment_filter_active=True),
    )
    assert rows.size == 5
    q = cat.embeddings[0].copy()
    faiss_rows, faiss_scores = search_faiss_ip(cat.embeddings, q, rows, top_k=3)
    np_rows, np_scores = numpy_topk_ip(cat.embeddings, q, rows, top_k=3)
    assert faiss_rows.tolist() == np_rows.tolist()
    np.testing.assert_allclose(faiss_scores, np_scores, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("top_k", [1, 5, 40])
def test_faiss_handles_top_k(top_k):
    products = [_prod(f"p{i}", "Shirt", i) for i in range(8)]
    cat = _catalog_with_emb(products)
    rows = np.arange(8, dtype=np.int32)
    q = np.ones(cat.embeddings.shape[1], dtype=np.float32)
    hit, scores = search_faiss_ip(cat.embeddings, q, rows, top_k=top_k)
    assert len(hit) == min(top_k, 8)
    assert len(scores) == len(hit)
