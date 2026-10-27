from backend.engine.catalog import Product
from backend.engine.category_resolver import (
    build_category_index,
    normalize_category_key,
    product_matches_categories,
    resolve_to_catalog_categories,
)
from backend.engine.dialog_policy import decide_action, sync_eligible_categories
from backend.engine.eligibility import Constraints, constraints_from_session, is_eligible
from backend.engine.judge_vision import JudgedProduct
from backend.engine.select import select_recommendations
from backend.engine.session import PendingQuestion, SessionState
from backend.engine.catalog import CatalogIndex


def _product(pid: str, category: str, title: str = "", price: float = 1000.0) -> Product:
    return Product(
        product_id=pid,
        title=title or f"{category} item",
        brand_name="Test",
        category=category,
        price_raw=str(price),
        price=price,
        currency="BDT",
        image_urls=[],
        url="",
    )


def test_tshirt_is_not_shirt_by_substring():
    assert normalize_category_key("T-Shirt") != normalize_category_key("Shirt")
    assert normalize_category_key("tshirt") == normalize_category_key("T-Shirt")
    index = build_category_index(["T-Shirt", "Shirt", "Polo Shirt"])
    resolved = resolve_to_catalog_categories(
        garment_value="T-Shirt",
        candidates=None,
        catalog_index=index,
    )
    assert resolved == ["T-Shirt"]
    assert not product_matches_categories(category="Shirt", allowed=resolved)
    assert product_matches_categories(category="T-Shirt", allowed=resolved)


def test_tee_alias_maps_only_to_existing_tshirt():
    index = build_category_index(["T-Shirt", "Shirt"])
    index["tee"] = index["tshirt"]
    resolved = resolve_to_catalog_categories(
        garment_value="tee",
        candidates=None,
        catalog_index=index,
    )
    assert resolved == ["T-Shirt"]
    assert "Shirt" not in resolved


def test_ambiguous_union_preserves_plausible_families():
    index = build_category_index(["T-Shirt", "Shirt", "Polo Shirt"])
    resolved = resolve_to_catalog_categories(
        garment_value=None,
        candidates=["T-Shirt", "Polo Shirt", "sleeveless vest"],
        catalog_index=index,
    )
    assert set(resolved) == {"T-Shirt", "Polo Shirt"}


def test_eligibility_excludes_formal_shirt_when_tshirt_required():
    index = build_category_index(["T-Shirt", "Shirt"])
    catalog = CatalogIndex(
        products=[],
        by_id={},
        embeddings=None,
        embedding_ids=[],
        encoder_name="test",
        intelligence_count=0,
        category_index=index,
        categories=["T-Shirt", "Shirt"],
    )
    session = SessionState(session_id="qb1")
    session.apply_operations(
        [
            {
                "slot": "garment",
                "operation": "replace",
                "value": "T-Shirt",
                "source": "explicit",
                "status": "known",
            }
        ]
    )
    sync_eligible_categories(session, index)
    constraints = constraints_from_session(session, catalog)
    tee = _product("1", "T-Shirt")
    shirt = _product("2", "Shirt", title="Formal Office Shirt")
    assert is_eligible(tee, constraints)[0] is True
    ok, reason = is_eligible(shirt, constraints)
    assert ok is False
    assert reason == "garment_mismatch"


def test_select_strong_only_no_weak_padding():
    tee = _product("1", "T-Shirt")
    weak_shirt = _product("2", "Shirt")
    unjudged = _product("3", "T-Shirt")
    rejected = _product("4", "T-Shirt")
    judged = [
        JudgedProduct(product=tee, fit="strong", reason="match", retrieval_score=0.5),
        JudgedProduct(product=weak_shirt, fit="weak", reason="ok-ish", retrieval_score=0.99),
        JudgedProduct(product=unjudged, fit="unjudged", reason="missing", retrieval_score=0.9),
        JudgedProduct(product=rejected, fit="reject", reason="no", retrieval_score=0.8),
    ]
    chosen = select_recommendations(judged, max_products=3)
    assert len(chosen) == 1
    assert chosen[0].product.product_id == "1"


def test_select_prefers_strong_over_higher_retrieval_weak():
    strong_low = JudgedProduct(
        product=_product("a", "T-Shirt"),
        fit="strong",
        reason="good",
        retrieval_score=0.4,
    )
    weak_high = JudgedProduct(
        product=_product("b", "T-Shirt"),
        fit="weak",
        reason="meh",
        retrieval_score=0.99,
    )
    chosen = select_recommendations([weak_high, strong_low], max_products=3)
    assert [c.product.product_id for c in chosen] == ["a"]


def test_commit_integrity_clears_assumption_when_garment_known():
    s = SessionState(session_id="qb2")
    s.working_assumption = "T-Shirt"
    s.apply_operations(
        [
            {
                "slot": "garment",
                "operation": "replace",
                "value": "T-Shirt",
                "source": "explicit",
                "status": "known",
                "candidates": [],
            }
        ]
    )
    s.set_pending(
        PendingQuestion(
            id="q1",
            type="choice",
            slot="garment",
            prompt="which?",
            options=["T-Shirt", "Vest"],
        )
    )
    s.commit_integrity()
    assert s.working_assumption is None
    assert s.pending_question is None
    assert s.get("garment").candidates == []


def test_decide_action_does_not_force_ask_for_empty_style():
    s = SessionState(session_id="qb3")
    s.apply_operations(
        [
            {
                "slot": "garment",
                "operation": "replace",
                "value": "T-Shirt",
                "source": "explicit",
                "status": "known",
            },
            {
                "slot": "audience",
                "operation": "replace",
                "value": "menswear",
                "source": "explicit",
            },
            {
                "slot": "color",
                "operation": "replace",
                "value": "blue",
                "source": "explicit",
            },
        ]
    )
    # clarification_useful=False even though style/occasion empty
    action = decide_action("search", s, clarification_useful=False, validation={"resolved": False})
    assert action == "search"
    # Mistaken ask without usefulness → search when garment known
    action2 = decide_action("ask", s, clarification_useful=False, validation={"resolved": False})
    assert action2 == "search"


def test_empty_category_fails_hard_garment_filter():
    constraints = Constraints(
        allowed_categories=["T-Shirt"],
        garment_filter_active=True,
    )
    blank = _product("x", "")
    assert is_eligible(blank, constraints)[0] is False
