"""Recovery offer ↔ response consistency — no orphan authorization asks."""
from __future__ import annotations

from backend.engine.catalog_availability import honest_availability_message
from backend.engine.dialog_policy import (
    compose_search_message,
    finalize_recommend_response,
    validated_live_offer,
)
from backend.engine.session import PendingOffer, PendingQuestion, SessionState
from backend.engine.shopping_goal import sync_shopping_goal


def test_compose_search_empty_has_no_relax_cta():
    s = SessionState(session_id="rc_c1")
    msg = compose_search_message(s, None, [])
    assert "relax a constraint" not in msg.lower()
    assert "শর্ত একটু বদলে" not in msg
    assert "couldn't find" in msg.lower() or "পাইনি" in msg or "good match" in msg.lower()


def test_honest_availability_is_fact_only():
    s = SessionState(session_id="rc_c2")
    s.requested_garment = "bikini"
    s.last_catalog_resolution = {
        "status": "no_verified_match",
        "requested_garment": "bikini",
        "message_key": "no_verified_match",
        "broader_candidates": ["Swimwear"],
    }
    msg = honest_availability_message(s)
    assert "consider" not in msg.lower()
    assert "?" not in msg
    assert "bikini" in msg.lower() or "যাচাই" in msg


def test_finalize_no_offer_empty_results_fact_only():
    s = SessionState(session_id="rc_c3")
    sync_shopping_goal(s)
    s.requested_garment = "bikini"
    s.last_catalog_resolution = {
        "status": "no_verified_match",
        "requested_garment": "bikini",
        "can_claim_available": False,
    }
    action, message, products, outfits = finalize_recommend_response(
        s,
        action="search",
        products=[],
        outfits=[],
        failure_stage="all_rejected_by_product_judge",
        reply_draft="Want to relax a constraint and try again?",
    )
    assert action == "chat"
    assert products == []
    assert "relax a constraint" not in message.lower()
    assert validated_live_offer(s) is None


def test_finalize_valid_offer_uses_prompt():
    s = SessionState(session_id="rc_c4")
    g = sync_shopping_goal(s)
    s.requested_garment = "Shirt"
    s.pending_offer = PendingOffer(
        offer_id="o1",
        proposed_change={"scope": "global", "slot": "color", "operation": "remove"},
        prompt="I couldn't find a suitable Shirt in your preferred color. See other colors?",
        goal_id=g.goal_id,
        goal_preference_revision=g.preference_revision,
        txn_status="proposed",
        consumed=False,
    )
    action, message, products, outfits = finalize_recommend_response(
        s,
        action="search",
        products=[],
        outfits=[],
        failure_stage="all_rejected_by_product_judge",
        reply_draft="Want to relax a constraint and try again?",
    )
    assert action == "ask"
    assert message == s.pending_offer.prompt
    assert "relax a constraint" not in message.lower()


def test_finalize_rejects_stale_goal_offer():
    s = SessionState(session_id="rc_c5")
    g = sync_shopping_goal(s)
    s.requested_garment = "Shirt"
    s.pending_offer = PendingOffer(
        offer_id="stale",
        proposed_change={"scope": "global", "slot": "color", "operation": "remove"},
        prompt="Drop color?",
        goal_id="goal_old_other",
        goal_preference_revision=0,
        txn_status="proposed",
        consumed=False,
    )
    assert validated_live_offer(s) is None
    action, message, _, _ = finalize_recommend_response(
        s,
        action="search",
        products=[],
        outfits=[],
        failure_stage="all_rejected_by_product_judge",
        reply_draft=None,
    )
    assert action == "chat"
    assert "Drop color?" not in message
    assert s.pending_offer is None or s.pending_offer.consumed


def test_finalize_partial_outfit_preserves_cards_with_offer():
    s = SessionState(session_id="rc_c6")
    g = sync_shopping_goal(s)
    s.pending_offer = PendingOffer(
        offer_id="o2",
        proposed_change={
            "scope": "item",
            "item_id": "item_2",
            "slot": "color",
            "operation": "remove",
        },
        prompt="Widen color on your bottom?",
        goal_id=g.goal_id,
        goal_preference_revision=g.preference_revision,
        txn_status="proposed",
    )
    products = [{"productId": "p1", "title": "Shirt"}]
    outfits = [{"completeness": "partial", "outfitId": "partial_1"}]
    action, message, out_p, out_o = finalize_recommend_response(
        s,
        action="search",
        products=products,
        outfits=outfits,
        failure_stage="no_compatible_combination",
        reply_draft=None,
    )
    assert action == "ask"
    assert out_p == products
    assert out_o == outfits
    assert "Widen color" in message


def test_affirmation_only_flag_vs_substantive():
    """Bare sure without offer should not look like substantive shopping intent."""
    assert _bare("sure")
    assert _bare("ok")
    assert not _looks_substantive_message("sure")
    assert _looks_substantive_message("okay, show me a different dress")


def _bare(msg: str) -> bool:
    from backend.engine.pipeline import _is_bare_affirmation

    return _is_bare_affirmation(msg)


def _looks_substantive_message(msg: str) -> bool:
    # Mirrors converse substantive_updates spirit for utterance content
    if _bare(msg):
        return False
    return len(msg.strip()) > 12


def test_clarification_pending_preserved_without_recovery_offer():
    s = SessionState(session_id="rc_c7")
    sync_shopping_goal(s)
    s.set_pending(
        PendingQuestion(
            id="q_color",
            type="open",
            slot="color",
            prompt="Any color preference?",
            required_for_search=False,
            created_at_version=0,
        )
    )
    action, message, products, _ = finalize_recommend_response(
        s,
        action="ask",
        products=[],
        outfits=[],
        failure_stage=None,
        reply_draft=None,
    )
    assert action == "ask"
    assert products == []
    assert "color" in message.lower() or "?" in message
    assert "relax a constraint" not in message.lower()


def test_unbound_offer_not_validated():
    s = SessionState(session_id="rc_c8")
    sync_shopping_goal(s)
    s.pending_offer = PendingOffer(
        offer_id="legacy",
        proposed_change={"scope": "global", "slot": "color", "operation": "remove"},
        prompt="Drop color?",
        goal_id=None,
        txn_status="proposed",
    )
    assert validated_live_offer(s) is None
