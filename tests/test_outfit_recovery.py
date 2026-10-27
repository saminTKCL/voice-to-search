from backend.engine.catalog import CatalogIndex, Product
from backend.engine.category_resolver import build_category_index
from backend.engine.eligibility import is_eligible
from backend.engine.judge_vision import JudgedProduct
from backend.engine.outfit_assemble import assemble_combinations, partial_from_strong
from backend.engine.outfit_plan import build_item_plans, total_budget
from backend.engine.outfit_retrieve import ItemCandidates
from backend.engine.recovery import accept_pending_offer, install_recovery_offer
from backend.engine.search_diagnosis import SearchDiagnosis, search_fingerprint
from backend.engine.session import OutfitItem, PendingOffer, SessionState
from backend.engine.recovery import CounterfactualResult


def _product(pid: str, category: str, price: float = 1000.0) -> Product:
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


def _catalog(categories: list[str]) -> CatalogIndex:
    index = build_category_index(categories)
    return CatalogIndex(
        products=[],
        by_id={},
        embeddings=None,
        embedding_ids=[],
        encoder_name="test",
        intelligence_count=0,
        category_index=index,
        categories=categories,
    )


def test_item_id_scoped_update_does_not_corrupt_sibling():
    s = SessionState(session_id="o1")
    s.apply_operations(
        [
            {"slot": "recommendation_mode", "operation": "replace", "value": "outfit"},
            {
                "slot": "outfit_items",
                "operation": "replace",
                "value": [
                    {
                        "item_id": "item_1",
                        "role": "top",
                        "garment": "Shirt",
                        "style": "casual",
                        "status": "known",
                    },
                    {
                        "item_id": "item_2",
                        "role": "bottom",
                        "garment": "Pants",
                        "status": "known",
                    },
                ],
            },
        ]
    )
    s.apply_operations(
        [
            {
                "slot": "outfit_item",
                "operation": "replace",
                "item_id": "item_2",
                "color": "dark",
            }
        ]
    )
    assert s.get_item("item_1").garment == "Shirt"
    assert s.get_item("item_1").color is None
    assert s.get_item("item_2").color == "dark"
    assert s.get_item("item_2").garment == "Pants"


def test_per_item_constraints_do_not_intersect_categories():
    catalog = _catalog(["Shirt", "Pants", "Trousers"])
    s = SessionState(session_id="o2")
    s.recommendation_mode = "outfit"
    s.outfit_items = [
        OutfitItem(item_id="item_1", role="top", garment="Shirt", status="known"),
        OutfitItem(item_id="item_2", role="bottom", garment="Pants", status="known"),
    ]
    plans = build_item_plans(s, catalog)
    assert plans[0].constraints.allowed_categories == ["Shirt"]
    assert plans[1].constraints.allowed_categories == ["Pants"]
    shirt = _product("s1", "Shirt")
    pant = _product("p1", "Pants")
    assert is_eligible(shirt, plans[0].constraints)[0]
    assert not is_eligible(pant, plans[0].constraints)[0]
    assert is_eligible(pant, plans[1].constraints)[0]
    assert not is_eligible(shirt, plans[1].constraints)[0]


def test_assemble_enforces_total_budget():
    shirt = JudgedProduct(
        product=_product("s1", "Shirt", 2500),
        fit="strong",
        reason="ok",
        retrieval_score=0.5,
    )
    pant = JudgedProduct(
        product=_product("p1", "Pants", 2000),
        fit="strong",
        reason="ok",
        retrieval_score=0.5,
    )
    cands = [
        ItemCandidates(
            item_id="item_1",
            role="top",
            visual_description="shirt",
            strong=[shirt],
        ),
        ItemCandidates(
            item_id="item_2",
            role="bottom",
            visual_description="pants",
            strong=[pant],
        ),
    ]
    combos, fail = assemble_combinations(cands, budget_max=4000)
    assert combos == []
    assert fail == "budget_blocks_combinations"
    combos2, fail2 = assemble_combinations(cands, budget_max=5000)
    assert len(combos2) == 1
    assert fail2 is None
    assert combos2[0].total_price == 4500


def test_offer_accept_is_one_shot():
    catalog = _catalog(["Shirt", "Jeans", "Pants"])
    s = SessionState(session_id="o3")
    s.recommendation_mode = "outfit"
    s.outfit_items = [
        OutfitItem(item_id="item_1", role="top", garment="Shirt", status="known"),
        OutfitItem(item_id="item_2", role="bottom", garment="Pants", status="known"),
    ]
    s.state_version = 3
    diag = SearchDiagnosis(stage="no_compatible_combination", fingerprint="abc")
    cf = CounterfactualResult(
        change={
            "scope": "item",
            "item_id": "item_2",
            "slot": "garment",
            "operation": "replace",
            "value": "Jeans",
        },
        prompt="Try jeans?",
        evidence={"metrics": {"strong_total": 2, "combo_count": 1}},
        improved=True,
        fingerprint_after="def",
    )
    offer = install_recovery_offer(s, diag, cf)
    assert offer.state_version == 3
    assert s.pending_question is not None
    r1 = accept_pending_offer(s, catalog)
    assert r1["ok"] is True
    assert s.get_item("item_2").garment == "Jeans"
    assert s.pending_offer.consumed is True
    r2 = accept_pending_offer(s, catalog)
    assert r2["ok"] is False


def test_fingerprint_changes_with_item_garment():
    s = SessionState(session_id="o4")
    s.recommendation_mode = "outfit"
    s.outfit_items = [
        OutfitItem(item_id="item_1", role="top", garment="Shirt", status="known"),
    ]
    fp1 = search_fingerprint(s)
    s.outfit_items[0].garment = "Polo Shirt"
    fp2 = search_fingerprint(s)
    assert fp1 != fp2


def test_partial_from_strong():
    shirt = JudgedProduct(
        product=_product("s1", "Shirt"),
        fit="strong",
        reason="ok",
        retrieval_score=0.4,
    )
    cands = [
        ItemCandidates(
            item_id="item_1",
            role="top",
            visual_description="shirt",
            strong=[shirt],
        ),
        ItemCandidates(
            item_id="item_2",
            role="bottom",
            visual_description="pants",
            strong=[],
            failure="all_rejected_by_product_judge",
        ),
    ]
    partial = partial_from_strong(cands)
    assert partial is not None
    assert len(partial.pieces) == 1
    assert partial.pieces[0][0] == "item_1"


def test_total_budget_helper():
    s = SessionState(session_id="o5")
    s.apply_operations(
        [{"slot": "budget_max", "operation": "replace", "value": 4000, "source": "explicit"}]
    )
    assert total_budget(s) == 4000.0
