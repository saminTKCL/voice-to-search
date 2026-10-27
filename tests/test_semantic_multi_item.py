"""Semantic relationship grounding + multi-item goal fulfillment acceptance tests."""
from __future__ import annotations

from unittest.mock import patch

from backend.engine.catalog import CatalogIndex, Product
from backend.engine.category_resolver import build_category_index
from backend.engine.dialog_policy import finalize_recommend_response
from backend.engine.relationship_gate import (
    complement_add_change,
    gate_substitute_change,
    verify_substitute_suitability,
)
from backend.engine.semantic_suggestions import (
    apply_corrections_and_rejects,
    get_suggestion,
    label_was_rejected,
    register_suggestions,
)
from backend.engine.session import OutfitItem, SessionState
from backend.engine.shopping_goal import (
    compute_multi_item_outcome,
    independent_item_ids,
    sync_shopping_goal,
)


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


# --- Phase 1: grounded corrections ---


def test_correction_targets_suggestion_ids_preserves_request():
    s = SessionState(session_id="sem1")
    s.requested_garment = "lungi"
    s.apply_operations(
        [
            {
                "slot": "garment",
                "operation": "replace",
                "value": "lungi",
                "status": "known",
                "source": "explicit",
            }
        ]
    )
    rows = register_suggestions(s, ["Underwear", "Pants"], source="availability")
    assert len(rows) == 2
    sid = rows[0]["suggestion_id"]

    data = {
        "correction": {
            "target_type": "assistant_suggestion",
            "target_ids": [sid],
            "issue": "not what I meant",
        }
    }
    updates = [
        {"operation": "reject_suggestion", "target_id": sid},
        # LLM wrongly tries to rewrite garment — should still preserve via correction_only path
        # when applied through apply_corrections; here we only reject
    ]
    filtered, trace = apply_corrections_and_rejects(s, data, updates)
    assert trace["applied"] is True
    assert sid in trace["rejected_ids"]
    sug = get_suggestion(s, sid)
    assert sug and sug.get("rejected") is True
    assert s.requested_garment == "lungi"
    assert label_was_rejected(s, "Underwear")
    # Other suggestion still active
    assert not label_was_rejected(s, "Pants")


def test_correction_identifies_one_of_several():
    s = SessionState(session_id="sem2")
    rows = register_suggestions(s, ["A", "B", "C"], source="llm")
    only = rows[1]["suggestion_id"]
    data = {
        "correction": {
            "target_type": "assistant_suggestion",
            "target_ids": [only],
            "issue": "not B",
        }
    }
    _, trace = apply_corrections_and_rejects(s, data, [])
    assert trace["rejected_ids"] == [only]
    assert label_was_rejected(s, "B")
    assert not label_was_rejected(s, "A")
    assert not label_was_rejected(s, "C")


def test_correction_plus_new_request_transactional():
    s = SessionState(session_id="sem3")
    s.requested_garment = "lungi"
    rows = register_suggestions(s, ["Underwear"], source="availability")
    sid = rows[0]["suggestion_id"]
    data = {
        "correction": {
            "target_type": "assistant_suggestion",
            "target_ids": [sid],
            "issue": "wrong",
        }
    }
    updates = [
        {"operation": "reject_suggestion", "target_id": sid},
        {
            "slot": "garment",
            "operation": "replace",
            "value": "Shirt",
            "status": "known",
            "source": "explicit",
        },
    ]
    filtered, trace = apply_corrections_and_rejects(s, data, updates)
    assert trace["applied"] is True
    assert any(u.get("slot") == "garment" for u in filtered)
    s.apply_operations(filtered)
    assert label_was_rejected(s, "Underwear")
    assert s.scalar("garment") == "Shirt"


def test_ambiguous_those_no_unrelated_mutation():
    s = SessionState(session_id="sem4")
    s.requested_garment = "lungi"
    s.apply_operations(
        [
            {
                "slot": "garment",
                "operation": "replace",
                "value": "lungi",
                "status": "known",
                "source": "explicit",
            }
        ]
    )
    register_suggestions(s, ["Underwear"], source="availability")
    data = {
        "correction": {
            "target_type": "assistant_suggestion",
            "target_ids": [],  # ambiguous
            "issue": "those",
        }
    }
    # LLM also emits a bad garment remap — filtered path still returns other updates,
    # but empty target_ids → reason ambiguous; no reject applied
    updates = [
        {
            "slot": "garment",
            "operation": "replace",
            "value": "Underwear",
            "status": "known",
            "source": "inferred",
        }
    ]
    filtered, trace = apply_corrections_and_rejects(s, data, updates)
    assert trace["reason"] == "ambiguous_referent"
    assert not trace["applied"]
    assert not label_was_rejected(s, "Underwear")
    # Garment update still in filtered (compound allowed) — caller decides;
    # critical: no suggestion reject / no auto rewrite of request via correction
    assert s.requested_garment == "lungi"


def test_invalid_suggestion_ids_noop():
    s = SessionState(session_id="sem5")
    s.requested_garment = "gamcha"
    data = {
        "correction": {
            "target_type": "assistant_suggestion",
            "target_ids": ["suggestion_fake"],
            "issue": "nope",
        }
    }
    _, trace = apply_corrections_and_rejects(s, data, [])
    assert trace["reason"] == "invalid_suggestion_ids"
    assert s.requested_garment == "gamcha"


def test_rejected_suggestion_not_blindly_reregistered():
    s = SessionState(session_id="sem6")
    rows = register_suggestions(s, ["Underwear"], source="availability")
    apply_corrections_and_rejects(
        s,
        {
            "correction": {
                "target_type": "assistant_suggestion",
                "target_ids": [rows[0]["suggestion_id"]],
                "issue": "no",
            }
        },
        [{"operation": "reject_suggestion", "target_id": rows[0]["suggestion_id"]}],
    )
    again = register_suggestions(s, ["Underwear"], source="availability")
    assert again == []  # blocked until re-evaluated with new evidence path


# --- Phase 2: relationship evidence gate ---


def test_substitute_rejected_without_strong_evidence():
    catalog = _catalog(
        [_product("p1", "Underwear"), _product("p2", "Shirt")],
        ["Underwear", "Shirt"],
    )
    s = SessionState(session_id="sem7")
    s.requested_garment = "lungi"
    # Eligible products exist under Underwear, but mock judge returns no strong vs original
    with patch(
        "backend.engine.relationship_gate._strong_count_vs_requirement",
        return_value=0,
    ):
        ev = verify_substitute_suitability(
            s, catalog, "Underwear", relationship="substitute"
        )
    assert ev["verified"] is False
    assert ev["reason"] == "no_strong_suitability"
    assert ev["eligible"] > 0  # eligible alone insufficient

    change = {
        "slot": "garment",
        "operation": "replace",
        "value": "Underwear",
        "relationship": "substitute",
    }
    with patch(
        "backend.engine.relationship_gate._strong_count_vs_requirement",
        return_value=0,
    ):
        gate = gate_substitute_change(s, catalog, change)
    assert gate["allow"] is False


def test_complement_never_uses_replace_path():
    catalog = _catalog([_product("p1", "Belt")], ["Belt"])
    s = SessionState(session_id="sem8")
    s.requested_garment = "Shirt"
    change = {
        "slot": "garment",
        "operation": "replace",
        "value": "Belt",
        "relationship": "complement",
    }
    gate = gate_substitute_change(s, catalog, change)
    assert gate["allow"] is False
    assert gate["reason"] == "complement_not_replace"
    add = complement_add_change("Belt")
    assert add["operation"] == "add"
    assert add["relationship"] == "complement"
    assert add["slot"] == "outfit_item"


def test_roles_compatible_not_a_short_circuit():
    """Eligible count / label presence alone must not verify substitute."""
    catalog = _catalog([_product("p1", "Pants")], ["Pants"])
    s = SessionState(session_id="sem9")
    s.requested_garment = "lungi"
    with patch(
        "backend.engine.relationship_gate._strong_count_vs_requirement",
        return_value=0,
    ):
        ev = verify_substitute_suitability(
            s, catalog, "Pants", relationship="equivalent"
        )
    assert not ev["verified"]
    # No roles_compatible field in evidence API
    assert "roles_compatible" not in ev


# --- Phase 3: multi-item + coordination groups ---


def test_independent_items_no_coordination_group():
    s = SessionState(session_id="sem10")
    s.recommendation_mode = "multiple_independent_items"
    s.outfit_items = [
        OutfitItem(item_id="item_1", role="under", garment="Underwear", status="known"),
        OutfitItem(item_id="item_2", role="shoe", garment="Sneakers", status="known"),
    ]
    s.coordination_groups = []
    g = sync_shopping_goal(s)
    assert g.type == "multiple_independent_items"
    assert independent_item_ids(s) == ["item_1", "item_2"]


def test_shirt_trousers_wallet_mixed_groups():
    s = SessionState(session_id="sem11")
    s.recommendation_mode = "outfit"
    s.outfit_items = [
        OutfitItem(item_id="item_1", role="top", garment="Shirt", status="known"),
        OutfitItem(item_id="item_2", role="bottom", garment="Trousers", status="known"),
        OutfitItem(item_id="item_3", role="acc", garment="Wallet", status="known"),
    ]
    s.coordination_groups = [
        {"group_id": "cg_dinner", "item_ids": ["item_1", "item_2"]}
    ]
    g = sync_shopping_goal(s)
    assert "item_3" in independent_item_ids(s)
    assert "item_1" not in independent_item_ids(s)
    assert g.coordination_groups[0]["item_ids"] == ["item_1", "item_2"]


def test_partial_independent_fulfillment_outcome():
    s = SessionState(session_id="sem12")
    s.recommendation_mode = "multiple_independent_items"
    s.outfit_items = [
        OutfitItem(item_id="item_1", role="under", garment="Underwear", status="known"),
        OutfitItem(item_id="item_2", role="shoe", garment="Sneakers", status="known"),
    ]
    sync_shopping_goal(s)
    out = compute_multi_item_outcome(
        s,
        per_item_outcomes=[
            {"item_id": "item_1", "status": "fulfilled", "product_ids": ["u1"]},
            {
                "item_id": "item_2",
                "status": "miss",
                "product_ids": [],
                "failure_stage": "no_strong",
            },
        ],
        combination_judge_invoked=False,
    )
    assert out["outcome"] == "partially_fulfilled"
    assert out["combination_judge_invoked"] is False
    assert "item_1" in out["requirements_met"]
    assert "item_2" in out["requirements_unmet"]


def test_finalize_independent_partial_no_outfit_wording():
    s = SessionState(session_id="sem13")
    s.recommendation_mode = "multiple_independent_items"
    s.outfit_items = [
        OutfitItem(item_id="item_1", role="under", garment="Underwear", status="known"),
        OutfitItem(item_id="item_2", role="shoe", garment="Sneakers", status="known"),
    ]
    sync_shopping_goal(s)
    s.last_per_item_outcomes = [
        {"item_id": "item_1", "status": "fulfilled", "product_ids": ["u1"]},
        {"item_id": "item_2", "status": "miss", "product_ids": []},
    ]
    s.last_combination_judge_invoked = False
    products = [{"productId": "u1", "item_id": "item_1", "title": "Underwear"}]
    action, message, _, _ = finalize_recommend_response(
        s,
        action="search",
        products=products,
        outfits=[],
        failure_stage="no_strong_for_item",
        reply_draft=None,
    )
    assert action == "search"
    assert "coordinated outfit" not in message.lower()
    assert "Sneakers" in message or "sneakers" in message.lower()
    assert "Underwear" in message or "underwear" in message.lower()


def test_coordinated_outfit_still_uses_combo_wording():
    s = SessionState(session_id="sem14")
    s.recommendation_mode = "outfit"
    s.outfit_items = [
        OutfitItem(item_id="item_1", role="top", garment="Shirt", status="known"),
        OutfitItem(item_id="item_2", role="bottom", garment="Pants", status="known"),
    ]
    sync_shopping_goal(s)
    s.last_combination_judge_invoked = True
    s.last_per_item_outcomes = []
    action, message, _, _ = finalize_recommend_response(
        s,
        action="search",
        products=[{"productId": "s1", "item_id": "item_1"}],
        outfits=[{"outfitId": "partial_1", "completeness": "partial"}],
        failure_stage="no_compatible_combination",
        reply_draft=None,
    )
    assert "coordinated outfit" in message.lower() or "আউটফিট" in message


def test_item_scoped_outcome_update_only_failed_id():
    """Shopper later selects sneakers → only shoe item_id updates."""
    s = SessionState(session_id="sem15")
    s.recommendation_mode = "multiple_independent_items"
    s.outfit_items = [
        OutfitItem(item_id="item_1", role="under", garment="Underwear", status="known"),
        OutfitItem(item_id="item_2", role="shoe", garment="Sneakers", status="known"),
    ]
    sync_shopping_goal(s)
    compute_multi_item_outcome(
        s,
        per_item_outcomes=[
            {"item_id": "item_1", "status": "fulfilled", "product_ids": ["u1"]},
            {"item_id": "item_2", "status": "miss", "product_ids": []},
        ],
        combination_judge_invoked=False,
    )
    # Later: only sneakers fulfilled
    out = compute_multi_item_outcome(
        s,
        per_item_outcomes=[
            {"item_id": "item_1", "status": "fulfilled", "product_ids": ["u1"]},
            {"item_id": "item_2", "status": "fulfilled", "product_ids": ["sn1"]},
        ],
        combination_judge_invoked=False,
    )
    assert out["outcome"] == "completed"
    assert set(out["requirements_met"]) == {"item_1", "item_2"}


def test_snapshot_exposes_suggestions_and_groups():
    s = SessionState(session_id="sem16")
    register_suggestions(s, ["Pants"], source="llm", relationship="related")
    s.coordination_groups = [{"group_id": "cg1", "item_ids": ["a", "b"]}]
    snap = s.snapshot()
    assert snap["assistant_suggestions"]
    assert snap["assistant_suggestions"][0]["label"] == "Pants"
    assert snap["coordination_groups"][0]["group_id"] == "cg1"


def test_multilingual_correction_same_id_contract():
    """Bengali/Banglish corrections still resolve via suggestion_id, not phrase match."""
    s = SessionState(session_id="sem17")
    s.requested_garment = "লুঙ্গি"
    rows = register_suggestions(s, ["Underwear", "Pants"], source="availability")
    data = {
        "correction": {
            "target_type": "assistant_suggestion",
            "target_ids": [rows[0]["suggestion_id"]],
            "issue": "এগুলো না",
        }
    }
    _, trace = apply_corrections_and_rejects(
        s,
        data,
        [{"operation": "reject_suggestion", "target_id": rows[0]["suggestion_id"]}],
    )
    assert trace["applied"]
    assert s.requested_garment == "লুঙ্গি"
