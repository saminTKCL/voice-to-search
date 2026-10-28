from __future__ import annotations

from backend.engine.dialog_policy import (
    compose_search_message,
    finalize_recommend_response,
    install_pending_from_model,
)
from backend.engine.session import PendingQuestion, SessionState
from backend.engine.shopping_goal import sync_shopping_goal


def test_compose_search_strips_clarifying_ask_when_products():
    s = SessionState(session_id="dual1")
    s.apply_operations(
        [{"slot": "language", "operation": "replace", "value": "en", "status": "known"}]
    )
    products = [{"productId": "p1", "title": "Panjabi"}]
    msg = compose_search_message(
        s,
        "Here are panjabis — formal or casual?",
        products,
    )
    assert "?" not in msg
    assert "formal" not in msg.lower() or "look" in msg.lower()
    assert "look" in msg.lower() or "এইগুলো" in msg


def test_compose_search_keeps_presentational_draft():
    s = SessionState(session_id="dual2")
    s.apply_operations(
        [{"slot": "language", "operation": "replace", "value": "bn", "status": "known"}]
    )
    msg = compose_search_message(s, "কালো পাঞ্জাবি দেখাচ্ছি।", [{"productId": "p1"}])
    assert msg == "কালো পাঞ্জাবি দেখাচ্ছি।"


def test_finalize_clears_pending_when_showing_cards():
    s = SessionState(session_id="dual3")
    sync_shopping_goal(s)
    s.set_pending(
        PendingQuestion(
            id="q_style",
            type="choice",
            slot="style",
            prompt="Formal or casual?",
            options=["formal", "casual"],
            required_for_search=False,
            created_at_version=0,
        )
    )
    action, message, products, _ = finalize_recommend_response(
        s,
        action="search",
        products=[{"productId": "p1", "title": "x"}],
        outfits=[],
        failure_stage=None,
        reply_draft="Want formal or casual?",
    )
    assert action == "search"
    assert products
    assert s.pending_question is None
    assert "?" not in message


def test_style_choice_not_required_for_search_by_default():
    s = SessionState(session_id="dual4")
    install_pending_from_model(
        s,
        {
            "type": "choice",
            "slot": "style",
            "prompt": "Formal or casual?",
            "options": ["formal", "casual"],
        },
        clarification_useful=True,
    )
    assert s.pending_question is not None
    assert s.pending_question.required_for_search is False
