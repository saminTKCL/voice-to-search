from __future__ import annotations

from backend.engine.catalog import CatalogIndex, Product
from backend.engine.category_resolver import build_category_index
from backend.engine.dialog_policy import sync_eligible_categories
from backend.engine.eligibility import constraints_from_session
from backend.engine.session import SessionState, SlotValue


def _catalog(categories: list[str]) -> CatalogIndex:
    products = [
        Product(
            product_id=f"p-{c}",
            title=c,
            brand_name="T",
            category=c,
            price_raw="100",
            price=100.0,
            currency="BDT",
            image_urls=[],
            url="",
        )
        for c in categories
    ]
    index = build_category_index(categories)
    return CatalogIndex(
        products=products,
        by_id={p.product_id: p for p in products},
        embeddings=None,
        embedding_ids=[],
        encoder_name="test",
        intelligence_count=0,
        category_index=index,
        categories=categories,
    )


def test_stale_eligible_does_not_hijack_new_garment_constraints():
    catalog = _catalog(["Saree", "Panjabi", "Jeans"])
    s = SessionState(session_id="stale1")
    s.requested_garment = "spacesuits"
    s.apply_operations(
        [
            {
                "slot": "garment",
                "operation": "replace",
                "value": "spacesuits",
                "source": "explicit",
                "status": "known",
            }
        ]
    )
    # Leftover from prior saree turn
    s.slots["eligible_categories"] = SlotValue(
        value=["Saree"], source="inferred", status="known", candidates=[]
    )
    s.last_catalog_resolution = {
        "requested_garment": "spacesuits",
        "status": "no_verified_match",
        "resolved_categories": [],
        "exploratory_categories": [],
        "can_claim_available": False,
        "message_key": "no_verified_match",
    }
    s.search_interpretation = {
        "catalog_categories": [],
        "relationship": "unverified",
        "status": "no_verified_match",
    }
    c = constraints_from_session(s, catalog)
    assert c.allowed_categories == []
    assert c.garment_filter_active is True


def test_sync_eligible_does_not_recycle_stale_labels():
    cats = ["Saree", "Panjabi"]
    index = build_category_index(cats)
    s = SessionState(session_id="stale2")
    s.apply_operations(
        [
            {
                "slot": "garment",
                "operation": "replace",
                "value": "spacesuits",
                "source": "explicit",
                "status": "known",
            }
        ]
    )
    s.slots["eligible_categories"] = SlotValue(
        value=["Saree"], source="inferred", status="known", candidates=[]
    )
    sync_eligible_categories(s, index)
    assert s.scalar("eligible_categories") == []


def test_verified_garment_still_filters():
    catalog = _catalog(["Saree", "Jeans"])
    s = SessionState(session_id="stale3")
    s.requested_garment = "jeans"
    s.apply_operations(
        [
            {
                "slot": "garment",
                "operation": "replace",
                "value": "jeans",
                "source": "explicit",
                "status": "known",
            }
        ]
    )
    s.last_catalog_resolution = {
        "status": "verified_match",
        "resolved_categories": ["Jeans"],
        "can_claim_available": True,
    }
    c = constraints_from_session(s, catalog)
    assert c.allowed_categories == ["Jeans"]
