from backend.engine.dialog_policy import validate_pending_resolution, apply_resolution_to_state
from backend.engine.session import PendingQuestion, SessionState


def test_replace_color_and_garment_operations():
    s = SessionState(session_id="t1")
    s.apply_operations(
        [
            {"slot": "color", "operation": "add", "value": "blue", "source": "explicit"},
            {"slot": "garment", "operation": "add", "value": "shirt", "source": "explicit"},
        ]
    )
    assert s.scalar("color") == "blue"
    s.apply_operations(
        [
            {"slot": "color", "operation": "replace", "value": "black", "source": "explicit"},
            {"slot": "garment", "operation": "replace", "value": "T-Shirt", "source": "explicit"},
        ]
    )
    assert s.scalar("color") == "black"
    assert s.scalar("garment") == "T-Shirt"


def test_men_updates_audience_while_garment_pending():
    s = SessionState(session_id="t2")
    s.apply_operations(
        [
            {
                "slot": "color",
                "operation": "add",
                "value": "blue",
                "source": "explicit",
            },
            {
                "slot": "garment",
                "operation": "add",
                "status": "ambiguous",
                "candidates": ["T-Shirt", "Sleeveless Vest"],
                "source": "inferred",
            },
        ]
    )
    s.set_pending(
        PendingQuestion(
            id="q1",
            type="choice",
            slot="garment",
            prompt="T-shirt or sleeveless vest?",
            options=["T-Shirt", "Sleeveless Vest"],
        )
    )
    # Utterance "men" → audience update; pending not resolved by that alone
    s.apply_operations(
        [{"slot": "audience", "operation": "replace", "value": "men", "source": "explicit"}]
    )
    validation = validate_pending_resolution(
        s,
        {
            "question_id": "q1",
            "resolved": False,
            "selected_option": None,
            "reason": "audience update, not a garment choice",
        },
    )
    assert s.scalar("audience") == "menswear"
    assert s.scalar("color") == "blue"
    assert s.get("garment").status == "ambiguous"
    assert validation["resolved"] is False
    assert s.pending_question is not None


def test_bare_yes_does_not_resolve_choice():
    s = SessionState(session_id="t3")
    s.set_pending(
        PendingQuestion(
            id="q2",
            type="choice",
            slot="garment",
            prompt="T-shirt or vest?",
            options=["T-Shirt", "Sleeveless Vest"],
        )
    )
    # Model wrongly claims resolved without option — backend rejects
    validation = validate_pending_resolution(
        s,
        {"question_id": "q2", "resolved": True, "selected_option": None},
    )
    assert validation["resolved"] is False
    apply_resolution_to_state(s, validation)
    assert s.pending_question is not None


def test_bare_yes_message_blocks_choice_even_with_selected_option():
    s = SessionState(session_id="t3b")
    s.set_pending(
        PendingQuestion(
            id="q2b",
            type="choice",
            slot="garment",
            prompt="T-shirt or tank?",
            options=["T-Shirt", "Tank Top"],
        )
    )
    validation = validate_pending_resolution(
        s,
        {"question_id": "q2b", "resolved": True, "selected_option": "Tank Top"},
        user_message="yes",
    )
    assert validation["resolved"] is False
    assert validation.get("bare_affirmation_blocked") is True
    apply_resolution_to_state(s, validation)
    assert s.pending_question is not None


def test_unrelated_audience_answer_does_not_resolve_garment_choice():
    s = SessionState(session_id="t3c")
    s.set_pending(
        PendingQuestion(
            id="q2c",
            type="choice",
            slot="garment",
            prompt="T-shirt or tank?",
            options=["T-Shirt", "Tank Top"],
        )
    )
    validation = validate_pending_resolution(
        s,
        {"question_id": "q2c", "resolved": True, "selected_option": "Tank Top"},
        user_message="men",
    )
    assert validation["resolved"] is False
    apply_resolution_to_state(s, validation)
    assert s.pending_question is not None


def test_explicit_option_text_resolves_choice():
    s = SessionState(session_id="t3d")
    s.set_pending(
        PendingQuestion(
            id="q2d",
            type="choice",
            slot="garment",
            prompt="T-shirt or tank?",
            options=["T-Shirt", "Tank Top"],
        )
    )
    validation = validate_pending_resolution(
        s,
        {"question_id": "q2d", "resolved": True, "selected_option": "T-Shirt"},
        user_message="t-shirt",
    )
    assert validation["resolved"] is True
    assert validation["selected_option"] == "T-Shirt"


def test_yes_no_can_resolve_with_yes():
    s = SessionState(session_id="t4")
    s.set_pending(
        PendingQuestion(
            id="q3",
            type="yes_no",
            slot="style",
            prompt="Do you want something cheaper?",
            options=[],
        )
    )
    validation = validate_pending_resolution(
        s,
        {"question_id": "q3", "resolved": True, "selected_option": "yes"},
    )
    assert validation["resolved"] is True
    apply_resolution_to_state(s, validation)
    assert s.pending_question is None
