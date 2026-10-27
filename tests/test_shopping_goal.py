from __future__ import annotations

from backend.engine.recovery import accept_pending_offer, install_recovery_offer
from backend.engine.search_diagnosis import SearchDiagnosis
from backend.engine.session import OutfitItem, PendingOffer, PendingQuestion, SessionState
from backend.engine.shopping_goal import (
    ItemEvidence,
    compute_goal_outcome,
    ensure_item_evidence,
    merge_search_evidence,
    sync_shopping_goal,
    validate_recovery_action,
)
from backend.engine.dialog_policy import (
    apply_resolution_to_state,
    reconcile_pending_with_fresh_evidence,
    validate_pending_resolution,
)


def test_goal_independent_of_search_failure():
    s = SessionState(session_id="g1")
    s.recommendation_mode = "outfit"
    s.outfit_items = [
        OutfitItem(item_id="a1", role="r1", garment="CatA", status="known"),
        OutfitItem(item_id="a2", role="r2", garment="CatB", status="known"),
    ]
    g = sync_shopping_goal(s, goal_intent="continue")
    gid = g.goal_id
    s.last_goal_outcome = compute_goal_outcome(
        s,
        complete_outfit=False,
        partial_products=True,
        failure_stages={"primary": "no_compatible_combination"},
        requirements_met=["a2"],
        requirements_unmet=["a1"],
    )
    assert s.shopping_goal is not None
    assert s.shopping_goal.goal_id == gid
    assert s.shopping_goal.status == "incomplete"
    assert len(s.outfit_items) == 2


def test_occasion_alone_does_not_replace_goal():
    s = SessionState(session_id="g2")
    s.outfit_items = [OutfitItem(item_id="x1", role="r", garment="G1", status="known")]
    s.recommendation_mode = "outfit"
    g1 = sync_shopping_goal(s, goal_intent="continue")
    s.apply_operations(
        [{"slot": "occasion", "operation": "replace", "value": "wedding", "source": "explicit"}]
    )
    g2 = sync_shopping_goal(s, goal_intent="continue")
    assert g1.goal_id == g2.goal_id


def test_goal_intent_replace_mints_new_id():
    s = SessionState(session_id="g3")
    s.outfit_items = [OutfitItem(item_id="x1", role="r", garment="G1", status="known")]
    s.recommendation_mode = "outfit"
    g1 = sync_shopping_goal(s, goal_intent="continue")
    g2 = sync_shopping_goal(s, goal_intent="replace")
    assert g1.goal_id != g2.goal_id
    assert s.prior_goals and s.prior_goals[-1]["status"] == "abandoned"


def test_evidence_tiers_displayed_not_liked():
    s = SessionState(session_id="g4")
    s.outfit_items = [
        OutfitItem(item_id="i1", role="r1", garment="G1"),
        OutfitItem(item_id="i2", role="r2", garment="G2"),
    ]
    merge_search_evidence(
        s,
        per_item_strong={"i1": ["p_strong"]},
        displayed_by_item={"i1": ["p_shown"], "i2": ["p_shown2"]},
    )
    ev1 = ensure_item_evidence(s.outfit_items[0])
    assert "p_shown" in ev1.displayed
    assert "p_strong" in ev1.qualified
    assert "p_shown" not in ev1.positive_feedback
    assert "p_shown" not in ev1.selected


def test_pending_semantic_update_any_slot():
    """Generic open preference — not color-specific logic."""
    s = SessionState(session_id="g5")
    s.set_pending(
        PendingQuestion(
            id="q_style",
            type="open",
            slot="style",
            prompt="Any style preference?",
            created_at_version=s.state_version,
        )
    )
    version_before = s.state_version
    updates = [
        {"slot": "style", "operation": "replace", "value": "casual", "source": "explicit"}
    ]
    s.apply_operations(updates)
    validation = validate_pending_resolution(
        s, {"question_id": "q_style", "resolved": False}, user_message="casual is fine"
    )
    validation = reconcile_pending_with_fresh_evidence(
        s, validation, updates=updates, version_before=version_before
    )
    assert validation.get("cleared") is True
    assert s.pending_question is None


def test_delegation_no_hard_value():
    s = SessionState(session_id="g6")
    s.set_pending(
        PendingQuestion(
            id="q_p",
            type="open",
            slot="color",
            prompt="Color?",
            created_at_version=0,
        )
    )
    validation = validate_pending_resolution(
        s,
        {"question_id": "q_p", "resolution": "delegated", "delegated_slots": ["color"]},
        user_message="you decide",
    )
    apply_resolution_to_state(s, validation)
    assert s.pending_question is None
    assert "color" in s.delegated_slots
    assert s.scalar("color") is None


def test_validate_recovery_requires_authorization():
    s = SessionState(session_id="g7")
    s.outfit_items = [
        OutfitItem(item_id="i1", role="r1", garment="G1"),
        OutfitItem(item_id="i2", role="r2", garment="G2"),
    ]
    sync_shopping_goal(s)
    change = {
        "scope": "item",
        "item_id": "i1",
        "slot": "garment",
        "operation": "replace",
        "value": "G1b",
    }
    assert validate_recovery_action(s, change, authorized=False)["ok"] is False
    assert validate_recovery_action(s, change, authorized=True)["ok"] is True


def test_accept_offer_preserves_sibling_evidence():
    s = SessionState(session_id="g8")
    s.outfit_items = [
        OutfitItem(item_id="i1", role="r1", garment="G1"),
        OutfitItem(item_id="i2", role="r2", garment="G2"),
    ]
    sync_shopping_goal(s)
    ev2 = ensure_item_evidence(s.outfit_items[1])
    ev2.merge_ids("qualified", ["keep_me"])
    s.outfit_items[1].anchor_candidate_ids = ev2.revalidation_ids()

    class FakeCatalog:
        categories = ["G1", "G1b", "G2"]
        category_index = {"g1": "G1", "g1b": "G1b", "g2": "G2"}

    offer = PendingOffer(
        offer_id="off_1",
        proposed_change={
            "scope": "item",
            "item_id": "i1",
            "slot": "garment",
            "operation": "replace",
            "value": "G1b",
        },
        state_version=s.state_version,
        expected_search_change="fp_new",
        search_fingerprint_before="fp_old",
    )
    s.pending_offer = offer
    s.set_pending(
        PendingQuestion(id="q", type="yes_no", slot="pending_offer", prompt="Try G1b?")
    )
    out = accept_pending_offer(s, FakeCatalog())  # type: ignore[arg-type]
    assert out.get("ok") is True
    assert s.get_item("i2") is not None
    ev2b = ensure_item_evidence(s.get_item("i2"))
    assert "keep_me" in ev2b.qualified
    assert s.get_item("i1").garment == "G1b"


def test_complete_outcome_requires_full_goal():
    s = SessionState(session_id="g9")
    s.recommendation_mode = "outfit"
    s.outfit_items = [
        OutfitItem(item_id="i1", role="r1", garment="G1"),
        OutfitItem(item_id="i2", role="r2", garment="G2"),
        OutfitItem(item_id="i3", role="r3", garment="G3"),
    ]
    sync_shopping_goal(s)
    partial = compute_goal_outcome(
        s,
        complete_outfit=False,
        partial_products=True,
        requirements_met=["i1", "i2"],
        requirements_unmet=["i3"],
        failure_stages={"primary": "no_compatible_combination"},
    )
    assert partial["outcome"] == "partially_fulfilled"
    done = compute_goal_outcome(
        s,
        complete_outfit=True,
        partial_products=False,
        requirements_met=["i1", "i2", "i3"],
        requirements_unmet=[],
    )
    assert done["outcome"] == "completed"


def test_unfamiliar_three_role_goal_same_sync():
    s = SessionState(session_id="g10")
    s.recommendation_mode = "outfit"
    s.outfit_items = [
        OutfitItem(item_id="t1", role="layer", garment="Jacket"),
        OutfitItem(item_id="t2", role="mid", garment="Kurti"),
        OutfitItem(item_id="t3", role="base", garment="Leggings"),
    ]
    g = sync_shopping_goal(s)
    assert g.type == "outfit"
    assert set(g.item_ids) == {"t1", "t2", "t3"}
