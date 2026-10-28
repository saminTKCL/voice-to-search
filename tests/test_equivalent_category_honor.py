from __future__ import annotations

import unicodedata

from backend.engine.catalog import CatalogIndex, Product
from backend.engine.catalog_availability import (
    clear_resolution_cache,
    resolve_catalog_availability,
)
from backend.engine.category_resolver import (
    build_category_index,
    equivalent_categories_from_relationships,
    normalize_category_key,
)
from backend.engine.dialog_policy import sync_eligible_categories
from backend.engine.session import SessionState


def _product(pid: str, category: str, price: float = 500.0) -> Product:
    return Product(
        product_id=pid,
        title=f"{category} {pid}",
        brand_name="Test",
        category=category,
        price_raw=str(price),
        price=price,
        currency="BDT",
        image_urls=[],
        url="",
    )


def _catalog(products: list[Product], categories: list[str] | None = None) -> CatalogIndex:
    cats = categories or sorted({p.category for p in products})
    index = build_category_index(cats)
    by_id = {p.product_id: p for p in products}
    return CatalogIndex(
        products=products,
        by_id=by_id,
        embeddings=None,
        embedding_ids=[],
        encoder_name="test",
        intelligence_count=0,
        category_index=index,
        categories=cats,
    )


def setup_function():
    clear_resolution_cache()


def test_bengali_combining_marks_preserved():
    raw = "পাঞ্জাবি"
    key = normalize_category_key(raw)
    assert key
    assert any(unicodedata.category(c)[0] == "M" for c in key)


def test_equivalent_proposal_verifies_without_rewriting_request():
    catalog = _catalog(
        [_product("p1", "Panjabi"), _product("p2", "Panjabi")],
        ["Panjabi", "Kurta", "Shirt"],
    )
    session = SessionState(session_id="eq1")
    session.requested_garment = "পাঞ্জাবি"
    session.last_semantic_relationships = [
        {
            "catalog_label": "Panjabi",
            "relationship": "equivalent",
            "rationale": "Bangla name for Panjabi",
            "verified": False,
        }
    ]
    res = resolve_catalog_availability(session, catalog, use_cache=False)
    assert session.requested_garment == "পাঞ্জাবি"
    assert res["status"] == "verified_match"
    assert res["resolved_categories"] == ["Panjabi"]
    assert res["relationship"] == "equivalent"
    assert res["can_claim_available"] is True
    assert session.scalar("eligible_categories") == ["Panjabi"]


def test_substitute_does_not_auto_verify():
    catalog = _catalog([_product("p1", "Kurta")], ["Panjabi", "Kurta"])
    session = SessionState(session_id="eq2")
    session.requested_garment = "পাঞ্জাবি"
    session.last_semantic_relationships = [
        {
            "catalog_label": "Kurta",
            "relationship": "substitute",
            "rationale": "related",
            "verified": False,
        }
    ]
    res = resolve_catalog_availability(session, catalog, use_cache=False)
    assert session.requested_garment == "পাঞ্জাবি"
    assert res["status"] != "verified_match"
    assert res.get("can_claim_available") is False


def test_unknown_garment_honest_miss():
    catalog = _catalog([], ["Panjabi"])
    session = SessionState(session_id="eq3")
    session.requested_garment = "spacesuit"
    session.last_semantic_relationships = []
    res = resolve_catalog_availability(session, catalog, use_cache=False)
    assert res["status"] == "no_verified_match"
    assert res.get("can_claim_available") is False


def test_sync_eligible_honors_equivalent():
    cats = ["Panjabi", "Kurta"]
    index = build_category_index(cats)
    session = SessionState(session_id="eq4")
    session.requested_garment = "পাঞ্জাবি"
    session.apply_operations(
        [
            {
                "slot": "garment",
                "operation": "replace",
                "value": "পাঞ্জাবি",
                "source": "explicit",
                "status": "known",
            }
        ]
    )
    session.last_semantic_relationships = [
        {"catalog_label": "Panjabi", "relationship": "equivalent", "rationale": "x"}
    ]
    sync_eligible_categories(session, index)
    assert session.scalar("eligible_categories") == ["Panjabi"]
    assert session.requested_garment == "পাঞ্জাবি"


def test_equivalent_helper_filters_vocab():
    cats = ["Panjabi", "Shirt"]
    assert equivalent_categories_from_relationships(
        [{"catalog_label": "Panjabi", "relationship": "equivalent"}],
        catalog_categories=cats,
    ) == ["Panjabi"]
    assert (
        equivalent_categories_from_relationships(
            [{"catalog_label": "NotAThing", "relationship": "equivalent"}],
            catalog_categories=cats,
        )
        == []
    )
