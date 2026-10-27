"""Goal-bound, evidence-gated recovery contract — generic (no garment-specific branches)."""
from __future__ import annotations

from unittest.mock import patch

from backend.engine.catalog import CatalogIndex, Product
from backend.engine.category_resolver import build_category_index
from backend.engine.recovery import (
    accept_pending_offer,
    append_recovery_history,
    clear_cf_cache,
    generate_counterfactual_candidates,
    history_blocks_change,
    install_recovery_offer,
    json_key,
    mark_recovery_evaluation,
    run_counterfactual_recovery,
    CounterfactualResult,
)
from backend.engine.search_diagnosis import SearchDiagnosis, search_fingerprint
from backend.engine.session import OutfitItem, PendingOffer, PendingQuestion, SessionState
from backend.engine.shopping_goal import sync_shopping_goal, validate_recovery_action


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
    clear_cf_cache()


def test_new_garment_invalidates_stale_offer():
    catalog = _catalog([_product("s1", "Shirt")], ["Shirt"])
    s = SessionState(session_id="rc1")
    g = sync_shopping_goal(s)
    s.requested_garment = "old-term"
    s.apply_operations(
        [
            {
                "slot": "garment",
                "operation": "replace",
                "value": "old-term",
                "status": "known",
                "source": "explicit",
            },
            {
                "slot": "color",
                "operation": "replace",
                "value": "blue",
                "status": "known",
                "source": "explicit",
            },
        ]
    )
    s.state_version = 2
    s.pending_offer = PendingOffer(
        offer_id="old",
        proposed_change={"scope": "global", "slot": "color", "operation": "remove"},
        state_version=2,
        goal_id=g.goal_id,
        goal_preference_revision=0,
        requested_garment_at_offer="old-term",
        change_key='{"operation": "remove", "scope": "global", "slot": "color"}',
        txn_status="proposed",
        prompt="drop color?",
    )
    s.set_pending(
        PendingQuestion(
            id="q1", type="yes_no", slot="pending_offer", prompt="drop color?", created_at_version=2
        )
    )
    # New goal / request
    from backend.engine.catalog_availability import ensure_requested_garment

    ensure_requested_garment(s, "new-garment-term", force=True)
    sync_shopping_goal(s, goal_intent="replace")
    assert s.pending_offer is None or s.pending_offer.consumed
    assert s.shopping_goal.goal_id != g.goal_id
    # Accept must fail / no hijack
    s.pending_offer = PendingOffer(
        offer_id="old2",
        proposed_change={"scope": "global", "slot": "color", "operation": "remove"},
        state_version=s.state_version,
        goal_id=g.goal_id,  # stale
        requested_garment_at_offer="old-term",
        txn_status="proposed",
    )
    result = accept_pending_offer(s, catalog)
    assert result.get("ok") is False
    assert result.get("reason") in {"stale_goal", "garment_mismatch", "invariant_failed"}


def test_no_color_no_color_removal_candidate():
    catalog = _catalog([_product("s1", "Shirt")], ["Shirt"])
    s = SessionState(session_id="rc2")
    s.requested_garment = "Shirt"
    s.apply_operations(
        [
            {
                "slot": "garment",
                "operation": "replace",
                "value": "Shirt",
                "status": "known",
                "source": "explicit",
            }
        ]
    )
    assert s.scalar("color") is None
    diag = SearchDiagnosis(stage="all_rejected_by_product_judge", details={})
    cands = generate_counterfactual_candidates(s, diag, catalog)
    assert not any(c[0].get("slot") == "color" for c in cands)


def test_no_verified_match_without_cf_help_no_arbitrary_install():
    catalog = _catalog([_product("s1", "Shirt")], ["Shirt"])
    s = SessionState(session_id="rc3")
    sync_shopping_goal(s)
    s.requested_garment = "unmapped-rare"
    s.apply_operations(
        [
            {
                "slot": "garment",
                "operation": "replace",
                "value": "unmapped-rare",
                "status": "known",
                "source": "explicit",
            },
            {
                "slot": "color",
                "operation": "replace",
                "value": "purple",
                "status": "known",
                "source": "explicit",
            },
        ]
    )
    s.last_catalog_resolution = {
        "status": "no_verified_match",
        "exact_category_exists": False,
        "constraint_miss": False,
        "can_claim_available": False,
    }
    diag = SearchDiagnosis(
        stage="all_rejected_by_product_judge",
        fingerprint=search_fingerprint(s),
        details={},
    )

    def _no_improve(*args, **kwargs):
        return {
            "improved": False,
            "fingerprint_after": "xxxx",
            "metrics": {"eligible": 1, "strong_total": 0, "combo_count": 0},
            "reason": "no_goal_outcome_improvement",
        }

    with patch("backend.engine.recovery.evaluate_counterfactual", side_effect=_no_improve):
        cf = run_counterfactual_recovery(
            s, diag, catalog, "looking for unmapped-rare", baseline_strong=0
        )
    assert cf is None or cf.improved is False


def test_soft_color_cf_requires_strong_not_eligible_only():
    catalog = _catalog(
        [_product("s1", "Shirt"), _product("s2", "Shirt")],
        ["Shirt"],
    )
    s = SessionState(session_id="rc4")
    sync_shopping_goal(s)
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
                "slot": "color",
                "operation": "replace",
                "value": "dark-purple",
                "status": "known",
                "source": "explicit",
            },
        ]
    )
    diag = SearchDiagnosis(
        stage="all_rejected_by_product_judge",
        fingerprint=search_fingerprint(s),
    )
    # Eligible rises but zero strong → must not install as proven
    def _eligible_only(*args, **kwargs):
        change = args[2] if len(args) > 2 else kwargs.get("change")
        fp = search_fingerprint(s) + "alt"
        return {
            "improved": False,  # evaluate itself would say false for soft without strong
            "fingerprint_after": fp,
            "metrics": {"eligible": 12, "strong_total": 0, "combo_count": 0},
            "reason": "no_goal_outcome_improvement",
        }

    with patch("backend.engine.recovery.evaluate_counterfactual", side_effect=_eligible_only):
        cf = run_counterfactual_recovery(s, diag, catalog, "dark purple shirt", baseline_strong=0)
    assert cf is None


def test_soft_color_cf_strong_improvement_may_offer():
    catalog = _catalog([_product("s1", "Shirt")], ["Shirt"])
    s = SessionState(session_id="rc5")
    sync_shopping_goal(s)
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
                "slot": "color",
                "operation": "replace",
                "value": "dark-purple",
                "status": "known",
                "source": "explicit",
            },
        ]
    )
    fp0 = search_fingerprint(s)
    diag = SearchDiagnosis(stage="all_rejected_by_product_judge", fingerprint=fp0)

    def _strong(*args, **kwargs):
        return {
            "improved": True,
            "fingerprint_after": fp0 + "x",
            "metrics": {"eligible": 5, "strong_total": 3, "qualified": 3, "combo_count": 0},
            "reason": "ok",
        }

    with patch("backend.engine.recovery.evaluate_counterfactual", side_effect=_strong):
        cf = run_counterfactual_recovery(s, diag, catalog, "dark purple shirt", baseline_strong=0)
    assert cf is not None and cf.improved
    assert cf.change.get("slot") == "color"
    offer = install_recovery_offer(s, diag, cf)
    assert offer is not None
    assert offer.txn_status == "proposed"
    assert offer.goal_id == s.shopping_goal.goal_id
    assert offer.evidence_gate.get("counterfactual_qualified") == 3


def test_history_blocks_repeat_after_failed_then_other_action():
    s = SessionState(session_id="rc6")
    g = sync_shopping_goal(s)
    fp = "fp_abc"
    color_key = json_key({"scope": "global", "slot": "color", "operation": "remove"})
    style_key = json_key({"scope": "global", "slot": "style", "operation": "remove"})
    append_recovery_history(
        s, change_key=color_key, baseline_fingerprint=fp, outcome="failed_search"
    )
    append_recovery_history(
        s, change_key=style_key, baseline_fingerprint=fp, outcome="failed_search"
    )
    assert history_blocks_change(s, color_key, fp) is True
    assert history_blocks_change(s, style_key, fp) is True
    # New preference revision allows retry
    g.bump_preference_revision()
    assert history_blocks_change(s, color_key, "fp_new") is False


def test_accept_applies_once_and_advances_txn():
    catalog = _catalog([_product("s1", "Shirt")], ["Shirt"])
    s = SessionState(session_id="rc7")
    g = sync_shopping_goal(s)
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
                "slot": "color",
                "operation": "replace",
                "value": "red",
                "status": "known",
                "source": "explicit",
            },
        ]
    )
    s.state_version = 5
    fp_before = search_fingerprint(s)
    change = {"scope": "global", "slot": "color", "operation": "remove"}
    s.pending_offer = PendingOffer(
        offer_id="o1",
        proposed_change=change,
        state_version=5,
        goal_id=g.goal_id,
        goal_preference_revision=g.preference_revision,
        requested_garment_at_offer="Shirt",
        change_key=json_key(change),
        search_fingerprint_before=fp_before,
        expected_search_change=fp_before + "diff",
        txn_status="proposed",
        prompt="drop color?",
        evidence_gate={"counterfactual_qualified": 2},
    )
    s.set_pending(
        PendingQuestion(
            id="q", type="yes_no", slot="pending_offer", prompt="drop color?", created_at_version=5
        )
    )
    result = accept_pending_offer(s, catalog)
    assert result.get("ok") is True
    assert s.scalar("color") is None
    assert s.pending_offer.consumed is True
    assert s.pending_offer.txn_status == "applied"
    assert s.requested_garment == "Shirt"
    # Second accept cannot re-apply
    result2 = accept_pending_offer(s, catalog)
    assert result2.get("ok") is False


def test_decline_consumes_preserves_goal():
    s = SessionState(session_id="rc8")
    g = sync_shopping_goal(s)
    s.requested_garment = "Shirt"
    s.pending_offer = PendingOffer(
        offer_id="o2",
        proposed_change={"scope": "global", "slot": "color", "operation": "remove"},
        goal_id=g.goal_id,
        change_key="ck",
        txn_status="proposed",
    )
    s.set_pending(
        PendingQuestion(
            id="q", type="yes_no", slot="pending_offer", prompt="?", created_at_version=0
        )
    )
    s.decline_offer("shopper_declined")
    assert s.pending_offer.consumed is True
    assert s.pending_offer.txn_status == "declined"
    assert s.pending_question is None
    assert s.shopping_goal.goal_id == g.goal_id
    assert s.requested_garment == "Shirt"


def test_multilingual_yes_no_semantics_via_decline_accept_helpers():
    """Same contract helpers — language of utterance is handled in converse, not garment rules."""
    catalog = _catalog([_product("s1", "Shirt")], ["Shirt"])
    s = SessionState(session_id="rc9")
    g = sync_shopping_goal(s)
    s.requested_garment = "Shirt"
    s.state_version = 1
    change = {"scope": "global", "slot": "budget_max", "operation": "remove"}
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
                "value": 50,
                "status": "known",
                "source": "explicit",
            },
        ]
    )
    fp = search_fingerprint(s)
    s.pending_offer = PendingOffer(
        offer_id="bn",
        proposed_change=change,
        state_version=s.state_version,
        goal_id=g.goal_id,
        goal_preference_revision=0,
        requested_garment_at_offer="Shirt",
        change_key=json_key(change),
        search_fingerprint_before=fp,
        expected_search_change=fp + "z",
        txn_status="proposed",
    )
    assert accept_pending_offer(s, catalog).get("ok") is True
    assert s.scalar("budget_max") is None


def test_multi_item_validate_preserves_siblings():
    catalog = _catalog(
        [_product("s1", "Shirt"), _product("p1", "Pants")],
        ["Shirt", "Pants", "Jeans"],
    )
    s = SessionState(session_id="rc10")
    s.recommendation_mode = "outfit"
    s.outfit_items = [
        OutfitItem(item_id="item_1", role="top", garment="Shirt", status="known"),
        OutfitItem(item_id="item_2", role="bottom", garment="Pants", status="known", color="navy"),
    ]
    sync_shopping_goal(s)
    change = {
        "scope": "item",
        "item_id": "item_2",
        "slot": "color",
        "operation": "remove",
    }
    check = validate_recovery_action(s, change, catalog_categories=set(catalog.categories), authorized=True)
    assert check.get("ok") is True
    from backend.engine.recovery import _apply_change_to_shadow, _shadow_session

    shadow = _shadow_session(s)
    _apply_change_to_shadow(shadow, change, catalog)
    assert shadow.get_item("item_1").garment == "Shirt"
    assert shadow.get_item("item_2").color is None
    assert shadow.get_item("item_2").garment == "Pants"


def test_mark_recovery_evaluation_records_failed_search():
    s = SessionState(session_id="rc11")
    g = sync_shopping_goal(s)
    ck = "change-x"
    s.pending_offer = PendingOffer(
        offer_id="e1",
        proposed_change={"slot": "color", "operation": "remove", "scope": "global"},
        goal_id=g.goal_id,
        change_key=ck,
        search_fingerprint_before="fp1",
        txn_status="applied",
        consumed=True,
    )
    mark_recovery_evaluation(s, succeeded=False, evidence={"product_count": 0})
    assert s.pending_offer.txn_status == "failed"
    assert history_blocks_change(s, ck, "fp1") is True


def test_fingerprint_includes_soft_prefs():
    s = SessionState(session_id="rc12")
    s.apply_operations(
        [
            {
                "slot": "garment",
                "operation": "replace",
                "value": "Shirt",
                "status": "known",
                "source": "explicit",
            }
        ]
    )
    fp1 = search_fingerprint(s)
    s.apply_operations(
        [
            {
                "slot": "color",
                "operation": "replace",
                "value": "red",
                "status": "known",
                "source": "explicit",
            }
        ]
    )
    fp2 = search_fingerprint(s)
    assert fp1 != fp2
    s.last_visual_search_description = "red Shirt casual"
    fp3 = search_fingerprint(s)
    assert fp3 != fp2


def test_requested_garment_updates_on_force():
    from backend.engine.catalog_availability import ensure_requested_garment

    s = SessionState(session_id="rc13")
    ensure_requested_garment(s, "first")
    assert s.requested_garment == "first"
    ensure_requested_garment(s, "second")  # distinct → update
    assert s.requested_garment == "second"
    ensure_requested_garment(s, "third", force=True)
    assert s.requested_garment == "third"
