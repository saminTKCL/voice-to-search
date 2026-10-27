from __future__ import annotations

from backend.engine.dialog_policy import (
    decide_action,
    has_blocking_pending,
    install_pending_from_model,
    reconcile_pending_with_fresh_evidence,
    validate_pending_resolution,
    validate_turn_progress,
)
from backend.engine.outfit_expand import expand_outfit_from_single_item
from backend.engine.outfit_plan import _item_color_for_retrieval
from backend.engine.session import OutfitItem, PendingQuestion, SessionState


def test_old_known_color_does_not_resolve_new_color_question():
    s = SessionState(session_id="c1")
    s.apply_operations(
        [{"slot": "color", "operation": "replace", "value": "blue", "source": "explicit"}]
    )
    s.set_pending(
        PendingQuestion(
            id="q_color_new",
            type="open",
            slot="color",
            prompt="Keep blue or change?",
            scope="session",
            required_for_search=False,
            created_at_version=s.state_version,
        )
    )
    version_before = s.state_version
    validation = validate_pending_resolution(
        s, {"question_id": "q_color_new", "resolved": False}, user_message="hmm"
    )
    validation = reconcile_pending_with_fresh_evidence(
        s, validation, updates=[], version_before=version_before
    )
    assert validation.get("cleared") is False
    assert s.pending_question is not None
    assert s.scalar("color") == "blue"


def test_banglish_semantic_update_resolves_open_color():
    s = SessionState(session_id="c2")
    s.apply_operations(
        [
            {"slot": "garment", "operation": "replace", "value": "Shirt", "status": "known"},
            {"slot": "audience", "operation": "replace", "value": "men", "status": "known"},
        ]
    )
    s.set_pending(
        PendingQuestion(
            id="q1",
            type="open",
            slot="color",
            prompt="Any color preference?",
            created_at_version=s.state_version,
        )
    )
    version_before = s.state_version
    # Simulate LLM normalizing "kalo" / Bengali into color=black
    updates = [
        {"slot": "color", "operation": "replace", "value": "black", "source": "explicit", "status": "known"}
    ]
    s.apply_operations(updates)
    validation = validate_pending_resolution(
        s, {"question_id": "q1", "resolved": False}, user_message="kalo"
    )
    validation = reconcile_pending_with_fresh_evidence(
        s, validation, updates=updates, version_before=version_before
    )
    assert validation.get("cleared") is True
    assert validation.get("resolution") == "answered"
    assert s.pending_question is None
    assert s.scalar("color") == "black"


def test_delegation_resolves_without_inventing_hard_preference():
    s = SessionState(session_id="c3")
    s.apply_operations(
        [{"slot": "garment", "operation": "replace", "value": "Shirt", "status": "known"}]
    )
    s.set_pending(
        PendingQuestion(
            id="q_color_12",
            type="open",
            slot="color",
            prompt="Color?",
            scope="outfit",
            created_at_version=s.state_version,
        )
    )
    validation = validate_pending_resolution(
        s,
        {
            "question_id": "q_color_12",
            "resolution": "delegated",
            "delegated_slots": ["color"],
            "delegated_scope": "outfit",
        },
        user_message="কালার তুমি সাজেস্ট করো",
        data={"preference_delegation": ["color"]},
    )
    assert validation.get("cleared") is True
    assert validation.get("resolution") == "delegated"
    from backend.engine.dialog_policy import apply_resolution_to_state

    apply_resolution_to_state(s, validation)
    assert s.pending_question is None
    assert "color" in s.delegated_slots
    assert s.scalar("color") is None  # no invented hard color
    action = decide_action("ask", s, clarification_useful=False, validation=validation)
    assert action == "search"


def test_explicit_choice_supersedes_delegation():
    s = SessionState(session_id="c4")
    s.delegated_slots = ["color"]
    s.delegated_scope = "outfit"
    s.set_pending(
        PendingQuestion(
            id="q2",
            type="open",
            slot="color",
            prompt="Color?",
            created_at_version=0,
        )
    )
    version_before = s.state_version
    updates = [
        {"slot": "color", "operation": "replace", "value": "black", "source": "explicit"}
    ]
    s.apply_operations(updates)
    validation = reconcile_pending_with_fresh_evidence(
        s,
        {"resolved": False, "cleared": False},
        updates=updates,
        version_before=version_before,
    )
    assert validation.get("cleared") is True
    assert "color" not in s.delegated_slots
    assert s.scalar("color") == "black"


def test_outfit_expand_anchors_shown_not_as_favorites():
    s = SessionState(session_id="c5")
    s.apply_operations(
        [
            {"slot": "garment", "operation": "replace", "value": "Shirt", "status": "known"},
            {"slot": "audience", "operation": "replace", "value": "men", "status": "known"},
        ]
    )
    s.shown_ids = ["shirt_a", "shirt_b", "shirt_c"]
    s.recommendation_mode = "single_item"
    updates = [
        {"slot": "recommendation_mode", "operation": "replace", "value": "outfit"},
    ]
    s.apply_operations(updates)
    result = expand_outfit_from_single_item(
        s,
        mode_before="single_item",
        shown_ids_before=["shirt_a", "shirt_b", "shirt_c"],
        updates=updates,
    )
    assert s.recommendation_mode == "outfit"
    assert len(s.outfit_items) >= 2
    top = next(i for i in s.outfit_items if i.role == "top")
    assert top.anchor_candidate_ids == ["shirt_a", "shirt_b", "shirt_c"]
    # Anchors are candidates, not excluded/liked markers
    assert s.excluded_ids == []
    assert result.get("anchored") is True


def test_black_pants_only_does_not_force_shirt_color():
    s = SessionState(session_id="c6")
    s.recommendation_mode = "outfit"
    s.outfit_items = [
        OutfitItem(item_id="item_1", role="top", garment="Shirt", status="known"),
        OutfitItem(item_id="item_2", role="bottom", garment="Trousers", status="known", color="black"),
    ]
    shirt = s.get_item("item_1")
    pants = s.get_item("item_2")
    assert _item_color_for_retrieval(s, shirt) is None
    assert _item_color_for_retrieval(s, pants) == "black"


def test_outfit_delegated_palette_does_not_cascade_session_color():
    s = SessionState(session_id="c7")
    s.recommendation_mode = "outfit"
    s.delegated_slots = ["color"]
    s.delegated_scope = "outfit"
    s.apply_operations(
        [{"slot": "color", "operation": "replace", "value": "black", "source": "inferred"}]
    )
    s.outfit_items = [
        OutfitItem(item_id="item_1", role="top", garment="Shirt"),
        OutfitItem(item_id="item_2", role="bottom", garment="Trousers"),
    ]
    for it in s.outfit_items:
        assert _item_color_for_retrieval(s, it) is None


def test_unrelated_update_retains_pending():
    s = SessionState(session_id="c8")
    s.set_pending(
        PendingQuestion(
            id="q_g",
            type="choice",
            slot="garment",
            prompt="T-shirt or Shirt?",
            options=["T-Shirt", "Shirt"],
            required_for_search=True,
            created_at_version=0,
        )
    )
    version_before = s.state_version
    updates = [
        {"slot": "audience", "operation": "replace", "value": "men", "source": "explicit"}
    ]
    s.apply_operations(updates)
    validation = validate_pending_resolution(
        s,
        {"question_id": "q_g", "resolved": False},
        user_message="men",
    )
    validation = reconcile_pending_with_fresh_evidence(
        s, validation, updates=updates, version_before=version_before
    )
    assert s.pending_question is not None
    assert s.scalar("audience") in {"men", "menswear"}
    assert has_blocking_pending(s, validation)


def test_blocking_choice_guard_does_not_force_search():
    s = SessionState(session_id="c9")
    s.set_pending(
        PendingQuestion(
            id="q_g",
            type="choice",
            slot="garment",
            prompt="Which?",
            options=["T-Shirt", "Shirt"],
            required_for_search=True,
            created_at_version=0,
        )
    )
    validation = {"resolved": False, "cleared": False}
    action = decide_action("search", s, clarification_useful=True, validation=validation)
    assert action == "ask"
    progress = validate_turn_progress(
        s,
        action=action,
        clarification_useful=True,
        validation=validation,
        pending_key_before=s.pending_key(),
        resolved_this_turn=False,
    )
    assert progress["action"] == "ask"


def test_progress_guard_blocks_redundant_resolved_ask():
    s = SessionState(session_id="c10")
    s.apply_operations(
        [{"slot": "garment", "operation": "replace", "value": "Shirt", "status": "known"}]
    )
    s.last_resolved_pending_key = "color|open|session|"
    # Model tries to reinstall color ask after resolution
    install_pending_from_model(
        s,
        {
            "type": "open",
            "slot": "color",
            "prompt": "What color?",
            "options": [],
        },
        clarification_useful=True,
        block_slots=["color"],
    )
    assert s.pending_question is None
    progress = validate_turn_progress(
        s,
        action="ask",
        clarification_useful=True,
        validation={"resolved": True, "cleared": True, "resolution": "answered"},
        pending_key_before="color|open|session|",
        resolved_this_turn=True,
    )
    assert progress["action"] == "search"
    assert progress["corrected"] is True


def test_pants_added_optional_color_allows_search():
    s = SessionState(session_id="c11")
    s.recommendation_mode = "outfit"
    s.outfit_items = [
        OutfitItem(item_id="item_1", role="top", garment="Shirt", status="known"),
        OutfitItem(item_id="item_2", role="bottom", garment="Trousers", status="known"),
    ]
    s.set_pending(
        PendingQuestion(
            id="q_c",
            type="open",
            slot="color",
            prompt="Any color?",
            required_for_search=False,
            created_at_version=s.state_version,
        )
    )
    action = decide_action(
        "search",
        s,
        clarification_useful=False,
        validation={"resolved": False},
    )
    assert action == "search"
    assert not has_blocking_pending(s, {"resolved": False})
