"""Catalog-grounded availability & scoped substitution — generic (no garment-specific shortcuts)."""
from __future__ import annotations

from backend.engine.catalog import CatalogIndex, Product
from backend.engine.catalog_availability import (
    accept_scoped_alternative,
    availability_blocks_optional_clarify,
    clear_resolution_cache,
    demote_unauthorized_garment_remap,
    honest_availability_message,
    resolve_catalog_availability,
)
from backend.engine.category_resolver import build_category_index
from backend.engine.dialog_policy import decide_action
from backend.engine.eligibility import constraints_from_session, count_eligible
from backend.engine.recovery import _related_catalog_labels, accept_pending_offer
from backend.engine.session import OutfitItem, PendingOffer, PendingQuestion, SessionState
from backend.engine.shopping_goal import sync_shopping_goal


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


def test_demote_unauthorized_parent_remap_preserves_request():
    cats = ["Underwear", "Pants", "Shirt"]
    index = build_category_index(cats)
    s = SessionState(session_id="av1")
    s.requested_garment = "shopper-term-X"
    updates = [
        {
            "slot": "garment",
            "operation": "replace",
            "value": "Underwear",
            "source": "inferred",
            "status": "known",
        }
    ]
    out, broader = demote_unauthorized_garment_remap(s, updates, index)
    assert not any(u.get("slot") == "garment" for u in out if isinstance(u, dict))
    assert "Underwear" in broader
    assert s.requested_garment == "shopper-term-X"


def test_subtype_verified_without_renaming_request():
    """No exact category; broader products + strong probe → verified; request unchanged."""
    catalog = _catalog(
        [_product("u1", "Underwear"), _product("u2", "Underwear")],
        ["Underwear", "Pants", "Shirt"],
    )
    s = SessionState(session_id="av2")
    s.requested_garment = "unmapped-subtype"
    s.apply_operations(
        [
            {
                "slot": "garment",
                "operation": "replace",
                "value": "unmapped-subtype",
                "source": "explicit",
                "status": "known",
            }
        ]
    )

    def probe(**kwargs):
        return {
            "relationship_outcome": "match",
            "supported_match_count": 2,
            "alternative_count": 0,
            "uncertain_count": 0,
        }

    res = resolve_catalog_availability(
        s,
        catalog,
        broader_candidates=["Underwear"],
        run_visual_probe=True,
        visual_probe_fn=probe,
        use_cache=False,
    )
    assert res["status"] == "verified_match"
    assert res["can_claim_available"] is True
    assert s.requested_garment == "unmapped-subtype"
    assert "Underwear" in (s.search_interpretation or {}).get("catalog_categories", [])


def test_broader_visually_different_needs_scoped_permission():
    catalog = _catalog(
        [_product("u1", "Underwear")],
        ["Underwear", "Pants"],
    )
    s = SessionState(session_id="av3")
    s.requested_garment = "unmapped-subtype"

    def probe(**kwargs):
        return {
            "relationship_outcome": "alternative",
            "supported_match_count": 0,
            "alternative_count": 1,
            "uncertain_count": 0,
        }

    res = resolve_catalog_availability(
        s,
        catalog,
        broader_candidates=["Underwear"],
        run_visual_probe=True,
        visual_probe_fn=probe,
        use_cache=False,
    )
    assert res["status"] == "alternative_only"
    assert res["can_claim_available"] is False
    assert res.get("can_silently_substitute") is False
    assert s.requested_garment == "unmapped-subtype"


def test_uncertain_probe_no_fabricated_availability():
    catalog = _catalog([_product("u1", "Underwear")], ["Underwear"])
    s = SessionState(session_id="av4")
    s.requested_garment = "rare-item"

    def probe(**kwargs):
        return {
            "relationship_outcome": "uncertain",
            "supported_match_count": 0,
            "alternative_count": 0,
            "uncertain_count": 3,
        }

    res = resolve_catalog_availability(
        s,
        catalog,
        broader_candidates=["Underwear"],
        run_visual_probe=True,
        visual_probe_fn=probe,
        use_cache=False,
    )
    assert res["status"] == "no_verified_match"
    assert res["can_claim_available"] is False
    msg = honest_availability_message(s)
    assert "category doesn't exist" not in msg.lower()
    assert "don't carry" not in msg.lower()


def test_verification_failed_reports_uncertainty():
    catalog = _catalog([_product("u1", "Underwear")], ["Underwear"])
    s = SessionState(session_id="av4b")
    s.requested_garment = "rare-item"

    def probe(**kwargs):
        return {
            "relationship_outcome": "failed",
            "supported_match_count": 0,
            "alternative_count": 0,
            "uncertain_count": 0,
        }

    res = resolve_catalog_availability(
        s,
        catalog,
        broader_candidates=["Underwear"],
        run_visual_probe=True,
        visual_probe_fn=probe,
        use_cache=False,
    )
    assert res["status"] == "verification_failed"
    assert res["can_claim_available"] is False


def test_scoped_auth_does_not_widen_siblings():
    catalog = _catalog(
        [_product("p1", "Pants"), _product("s1", "Shirt")],
        ["Pants", "Shirt", "Jeans"],
    )
    s = SessionState(session_id="av5")
    s.recommendation_mode = "outfit"
    s.outfit_items = [
        OutfitItem(item_id="item_1", role="top", garment="Shirt", status="known"),
        OutfitItem(item_id="item_2", role="bottom", garment="shopper-bottom", status="known"),
    ]
    s.requested_garment = "shopper-bottom"
    sync_shopping_goal(s)
    auth = accept_scoped_alternative(
        s,
        offer_id="off1",
        proposed_alternative="Jeans",
        item_id="item_2",
    )
    assert auth["status"] == "accepted"
    assert auth["item_id"] == "item_2"
    assert auth["proposed_alternative"] == "Jeans"
    assert s.requested_garment == "shopper-bottom"
    assert s.get_item("item_1").garment == "Shirt"
    # Sibling not auto-authorized
    assert s.authorized_alternative["item_id"] == "item_2"


def test_constraint_miss_not_category_absence():
    catalog = _catalog(
        [_product("s1", "Shirt", price=5000)],
        ["Shirt"],
    )
    s = SessionState(session_id="av6")
    s.requested_garment = "Shirt"
    s.apply_operations(
        [
            {
                "slot": "garment",
                "operation": "replace",
                "value": "Shirt",
                "status": "known",
                "source": "explicit",
            },
            {
                "slot": "budget_max",
                "operation": "replace",
                "value": 100,
                "status": "known",
                "source": "explicit",
            },
        ]
    )
    res = resolve_catalog_availability(s, catalog, use_cache=False)
    assert res["exact_category_exists"] is True
    assert res["constraint_miss"] is True
    assert res["can_claim_available"] is False
    msg = honest_availability_message(s)
    assert "constraints" in msg.lower() or "শর্ত" in msg
    assert "doesn't exist" not in msg.lower()


def test_color_after_unresolved_does_not_rename_garment():
    cats = ["Underwear", "Shirt"]
    index = build_category_index(cats)
    s = SessionState(session_id="av7")
    s.requested_garment = "unmapped-term"
    s.apply_operations(
        [
            {
                "slot": "garment",
                "operation": "replace",
                "value": "unmapped-term",
                "status": "known",
                "source": "explicit",
            }
        ]
    )
    updates = [
        {
            "slot": "garment",
            "operation": "replace",
            "value": "Underwear",
            "source": "inferred",
        },
        {
            "slot": "color",
            "operation": "replace",
            "value": "black",
            "source": "explicit",
        },
    ]
    out, broader = demote_unauthorized_garment_remap(s, updates, index)
    assert "Underwear" in broader
    garment_ops = [u for u in out if isinstance(u, dict) and u.get("slot") == "garment"]
    assert not garment_ops or garment_ops[0].get("value") == "unmapped-term"
    color_ops = [u for u in out if isinstance(u, dict) and u.get("slot") == "color"]
    assert color_ops and color_ops[0]["value"] == "black"
    assert s.requested_garment == "unmapped-term"


def test_outfit_one_item_unverified_preserves_siblings():
    s = SessionState(session_id="av8")
    s.recommendation_mode = "outfit"
    s.outfit_items = [
        OutfitItem(item_id="a", role="r1", garment="Shirt", status="known"),
        OutfitItem(item_id="b", role="r2", garment="rare-garment", status="known"),
    ]
    g = sync_shopping_goal(s)
    s.requested_garment = "rare-garment"
    s.last_catalog_resolution = {
        "status": "no_verified_match",
        "requested_garment": "rare-garment",
        "can_claim_available": False,
    }
    assert len(s.outfit_items) == 2
    assert s.get_item("a").garment == "Shirt"
    assert s.shopping_goal.goal_id == g.goal_id


def test_optional_color_blocked_when_unverified():
    s = SessionState(session_id="av9")
    s.requested_garment = "unmapped"
    s.apply_operations(
        [
            {
                "slot": "garment",
                "operation": "replace",
                "value": "unmapped",
                "status": "known",
                "source": "explicit",
            }
        ]
    )
    s.last_catalog_resolution = {
        "status": "possible_match",
        "can_claim_available": False,
    }
    assert availability_blocks_optional_clarify(s) is True
    s.set_pending(
        PendingQuestion(
            id="q_c",
            type="open",
            slot="color",
            prompt="Color?",
            required_for_search=False,
            created_at_version=0,
        )
    )
    action = decide_action("ask", s, clarification_useful=True, validation={})
    assert action in {"search", "chat"}


def test_recovery_no_pant_substring_family():
    """'pant' must not appear as a substring family for unrelated terms."""
    catalog = _catalog(
        [_product("p1", "Pants"), _product("u1", "Underwear")],
        ["Pants", "Underwear", "Jeans"],
    )
    # Without proposed labels, unmapped term must not invent Pants from substring
    related = _related_catalog_labels("panties-like-term", catalog, proposed=None)
    assert "Pants" not in related
    assert "Jeans" not in related
    # Explicit proposed catalog labels are allowed
    related2 = _related_catalog_labels(
        "panties-like-term", catalog, proposed=["Underwear"]
    )
    assert related2 == ["Underwear"]


def test_accept_offer_records_scoped_auth():
    catalog = _catalog([_product("u1", "Underwear")], ["Underwear", "Shirt"])
    s = SessionState(session_id="av10")
    s.requested_garment = "shopper-term"
    s.apply_operations(
        [
            {
                "slot": "garment",
                "operation": "replace",
                "value": "shopper-term",
                "status": "known",
                "source": "explicit",
            }
        ]
    )
    s.state_version = 3
    s.pending_offer = PendingOffer(
        offer_id="o1",
        failure_stage="all_rejected_by_product_judge",
        proposed_change={
            "scope": "global",
            "slot": "garment",
            "operation": "replace",
            "value": "Underwear",
        },
        evidence={},
        state_version=3,
        requires_confirmation=True,
        consumed=False,
        prompt="Try Underwear?",
    )
    s.set_pending(
        PendingQuestion(
            id="q1",
            type="yes_no",
            slot="pending_offer",
            prompt="Try Underwear?",
            created_at_version=3,
        )
    )
    result = accept_pending_offer(s, catalog)
    assert result.get("ok") is True
    assert s.authorized_alternative is not None
    assert s.authorized_alternative["proposed_alternative"] == "Underwear"
    assert s.authorized_alternative["original_requirement"] == "shopper-term"
    assert s.requested_garment == "shopper-term"
    assert s.scalar("garment") == "Underwear"


def test_exploratory_eligibility_without_rewriting_request():
    catalog = _catalog(
        [_product("u1", "Underwear"), _product("s1", "Shirt")],
        ["Underwear", "Shirt"],
    )
    s = SessionState(session_id="av11")
    s.requested_garment = "unmapped-term"
    s.apply_operations(
        [
            {
                "slot": "garment",
                "operation": "replace",
                "value": "unmapped-term",
                "status": "known",
                "source": "explicit",
            }
        ]
    )
    s.search_interpretation = {
        "catalog_categories": ["Underwear"],
        "relationship": "possible_subtype",
    }
    c = constraints_from_session(s, catalog)
    assert c.allowed_categories == ["Underwear"]
    assert count_eligible(catalog.products, c) == 1
    assert s.requested_garment == "unmapped-term"
    assert s.scalar("garment") == "unmapped-term"
