from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from backend import config
from backend.engine import feedback_store
from backend.engine.feedback_interpret import interpret_feedback
from backend.engine.feedback_service import FeedbackError, record_impressions, submit_feedback
from backend.engine.session import OutfitItem, SessionState, SessionStore
from backend.engine.session_auth import hash_token, mint_session_token


@pytest.fixture()
def feedback_db(tmp_path, monkeypatch):
    db_path = tmp_path / "feedback_test.db"
    monkeypatch.setattr(config, "FEEDBACK_DB_PATH", db_path)
    feedback_store._INITIALIZED = False
    feedback_store.init_db()
    yield db_path
    feedback_store._INITIALIZED = False


def _seed_rec(
    session_id: str,
    recommendation_id: str = "rec_test1",
    products: list[str] | None = None,
    outfit_id: str | None = None,
    state_version: int = 1,
):
    products = products or ["p1", "p2"]
    feedback_store.insert_recommendation_event(
        recommendation_id=recommendation_id,
        session_id=session_id,
        state_version=state_version,
        action="search",
        recommendation_mode="single_item",
        state_snapshot={"garment": "shirt", "state_version": state_version},
        visual_search_description="blue shirt",
        failure_stage=None,
        model_versions={"app_version": "test"},
        catalog_version="abc",
    )
    for i, pid in enumerate(products):
        feedback_store.upsert_exposure(
            recommendation_id=recommendation_id,
            product_id=pid,
            outfit_id=outfit_id,
            item_id=f"item_{i+1}" if outfit_id else None,
            display_rank=i,
            considered=True,
            selected=True,
            returned=True,
            displayed=False,
        )
    return recommendation_id


def _session_with_token(sid: str = "s1", version: int = 3) -> tuple[SessionStore, SessionState, str]:
    store = SessionStore()
    raw = mint_session_token()
    state = SessionState(session_id=sid, session_token_hash=hash_token(raw), state_version=version)
    store._sessions[sid] = state
    return store, state, raw


def test_rate_displayed_product_persists(feedback_db):
    store, state, token = _session_with_token()
    rid = _seed_rec(state.session_id)
    feedback_store.mark_displayed(rid, ["p1"])
    service = MagicMock()
    out = submit_feedback(
        store,
        service,
        {
            "session_id": state.session_id,
            "session_token": token,
            "recommendation_id": rid,
            "state_version": state.state_version,
            "idempotency_key": "k1",
            "scope": "product",
            "product_id": "p1",
            "signal_type": "thumbs",
            "rating": 5,
            "apply_to_session": True,
        },
    )
    assert out["feedback_id"]
    assert out["idempotent_replay"] is False
    rows = feedback_store.export_rows()
    rated = [r for r in rows if r.get("product_id") == "p1" and r.get("human_rating") == 5]
    assert len(rated) == 1


def test_rate_unreturned_product_rejected(feedback_db):
    store, state, token = _session_with_token()
    rid = _seed_rec(state.session_id, products=["p1"])
    service = MagicMock()
    with pytest.raises(FeedbackError) as ei:
        submit_feedback(
            store,
            service,
            {
                "session_id": state.session_id,
                "session_token": token,
                "recommendation_id": rid,
                "scope": "product",
                "product_id": "p_other",
                "signal_type": "thumbs",
                "rating": 1,
                "idempotency_key": "k2",
            },
        )
    assert ei.value.status == 400


def test_bad_token_rejected(feedback_db):
    store, state, token = _session_with_token()
    rid = _seed_rec(state.session_id)
    with pytest.raises(FeedbackError) as ei:
        submit_feedback(
            store,
            MagicMock(),
            {
                "session_id": state.session_id,
                "session_token": "wrong",
                "recommendation_id": rid,
                "scope": "product",
                "product_id": "p1",
                "signal_type": "thumbs",
                "rating": 5,
                "idempotency_key": "k3",
            },
        )
    assert ei.value.status == 401


def test_idempotent_double_submit(feedback_db):
    store, state, token = _session_with_token()
    rid = _seed_rec(state.session_id)
    body = {
        "session_id": state.session_id,
        "session_token": token,
        "recommendation_id": rid,
        "state_version": state.state_version,
        "idempotency_key": "same-key",
        "scope": "product",
        "product_id": "p1",
        "signal_type": "thumbs",
        "rating": 5,
        "apply_to_session": True,
    }
    service = MagicMock()
    a = submit_feedback(store, service, body)
    b = submit_feedback(store, service, body)
    assert a["feedback_id"] == b["feedback_id"]
    assert b["idempotent_replay"] is True
    service.recommend.assert_not_called()


def test_stale_state_saves_without_apply(feedback_db):
    store, state, token = _session_with_token(version=10)
    rid = _seed_rec(state.session_id)
    with patch(
        "backend.engine.feedback_service.interpret_feedback",
        return_value={
            "updates": [{"slot": "style", "operation": "replace", "value": "casual"}],
            "should_refine": True,
            "exclude_product_ids": ["p1"],
            "reason": "should_not_run",
        },
    ) as mocked:
        out = submit_feedback(
            store,
            MagicMock(),
            {
                "session_id": state.session_id,
                "session_token": token,
                "recommendation_id": rid,
                "state_version": 1,
                "idempotency_key": "stale1",
                "scope": "product",
                "product_id": "p1",
                "signal_type": "thumbs",
                "rating": 1,
                "reasons": ["too_formal"],
                "apply_to_session": True,
                "request_refinement": True,
            },
        )
    assert out["applied"] is False
    assert out["apply_reason"] == "stale_state"
    mocked.assert_not_called()
    assert state.scalar("style") is None


def test_dislike_shirt_preserves_pants(feedback_db):
    store, state, token = _session_with_token()
    state.recommendation_mode = "outfit"
    state.outfit_items = [
        OutfitItem(item_id="item_1", role="top", garment="shirt", status="known"),
        OutfitItem(item_id="item_2", role="bottom", garment="Trousers", status="known"),
    ]
    rid = _seed_rec(state.session_id, products=["shirt_a", "pants_b"], outfit_id="out1")
    with patch(
        "backend.engine.feedback_service.interpret_feedback",
        return_value={
            "updates": [
                {
                    "slot": "excluded_ids",
                    "operation": "add",
                    "value": ["shirt_a"],
                    "source": "explicit",
                }
            ],
            "should_refine": False,
            "exclude_product_ids": ["shirt_a"],
            "preserve_item_ids": ["item_2"],
            "reason": "dislike_shirt_only",
        },
    ):
        submit_feedback(
            store,
            MagicMock(),
            {
                "session_id": state.session_id,
                "session_token": token,
                "recommendation_id": rid,
                "state_version": state.state_version,
                "idempotency_key": "shirt_only",
                "scope": "product",
                "product_id": "shirt_a",
                "item_id": "item_1",
                "signal_type": "thumbs",
                "rating": 1,
                "reasons": ["too_formal"],
                "apply_to_session": True,
            },
        )
    assert "shirt_a" in state.excluded_ids
    assert "pants_b" not in state.excluded_ids
    assert state.get_item("item_2") is not None
    assert state.get_item("item_2").garment == "Trousers"


def test_poor_outfit_rating_no_arbitrary_blame(feedback_db):
    store, state, token = _session_with_token()
    rid = _seed_rec(state.session_id, products=["a", "b"], outfit_id="out1")
    # Short-circuit path for outfit negative without reasons
    out = submit_feedback(
        store,
        MagicMock(),
        {
            "session_id": state.session_id,
            "session_token": token,
            "recommendation_id": rid,
            "state_version": state.state_version,
            "idempotency_key": "outfit_poor",
            "scope": "outfit",
            "outfit_id": "out1",
            "signal_type": "stars",
            "rating": 1,
            "apply_to_session": True,
            "request_refinement": False,
        },
    )
    assert out["applied"] is False
    assert out["apply_reason"] == "outfit_negative_no_blame"
    assert state.excluded_ids == []


def test_pairwise_requires_both_returned(feedback_db):
    store, state, token = _session_with_token()
    rid = _seed_rec(state.session_id, products=["p1"])
    with pytest.raises(FeedbackError):
        submit_feedback(
            store,
            MagicMock(),
            {
                "session_id": state.session_id,
                "session_token": token,
                "recommendation_id": rid,
                "scope": "preference",
                "preferred_product_id": "p1",
                "less_preferred_product_id": "p2",
                "signal_type": "preference",
                "idempotency_key": "pair1",
            },
        )


def test_impressions_only_mark_returned(feedback_db):
    store, state, token = _session_with_token()
    rid = _seed_rec(state.session_id, products=["p1"])
    result = record_impressions(
        store,
        recommendation_id=rid,
        session_id=state.session_id,
        session_token=token,
        product_ids=["p1", "p_fake"],
    )
    assert result["displayed_marked"] == 1
    assert "p_fake" in result["rejected_product_ids"]
    assert "p1" in feedback_store.list_displayed_product_ids(rid)


def test_interpret_positive_short_circuit():
    s = SessionState(session_id="x")
    out = interpret_feedback(
        s,
        {"scope": "product", "signal_type": "thumbs", "rating": 5, "product_id": "p1"},
    )
    assert out["updates"] == []
    assert out["should_refine"] is False


def test_admin_summary_fail_closed(feedback_db, monkeypatch):
    from fastapi import HTTPException
    from backend.app import feedback_summary

    monkeypatch.setattr(config, "FEEDBACK_ADMIN_TOKEN", "")
    with pytest.raises(HTTPException) as ei:
        feedback_summary(x_admin_token="anything")
    assert ei.value.status_code == 403

    monkeypatch.setattr(config, "FEEDBACK_ADMIN_TOKEN", "secret-admin")
    with pytest.raises(HTTPException) as ei2:
        feedback_summary(x_admin_token=None)
    assert ei2.value.status_code == 403
    with pytest.raises(HTTPException) as ei3:
        feedback_summary(x_admin_token="wrong")
    assert ei3.value.status_code == 403
    ok = feedback_summary(x_admin_token="secret-admin")
    assert "recommendation_events" in ok


def test_export_no_fabricated_negatives(feedback_db):
    store, state, token = _session_with_token()
    rid = _seed_rec(state.session_id, products=["p1", "p2"])
    # considered-only row
    feedback_store.upsert_exposure(
        recommendation_id=rid,
        product_id="p_considered_only",
        considered=True,
        selected=False,
        returned=False,
        displayed=False,
    )
    feedback_store.mark_displayed(rid, ["p1"])
    submit_feedback(
        store,
        MagicMock(),
        {
            "session_id": state.session_id,
            "session_token": token,
            "recommendation_id": rid,
            "state_version": state.state_version,
            "idempotency_key": "exp1",
            "scope": "product",
            "product_id": "p1",
            "signal_type": "thumbs",
            "rating": 5,
        },
    )
    rows = feedback_store.export_rows()
    considered = [r for r in rows if r.get("product_id") == "p_considered_only"]
    assert len(considered) == 1
    assert considered[0]["human_rating"] is None
    assert considered[0]["derived_training_label"] is None
    assert considered[0]["candidate_stage"]["displayed"] is False
    # No invented negative label
    assert considered[0]["human_rating"] is None


def test_nl_negative_uses_interpret_pipeline(feedback_db):
    store, state, token = _session_with_token()
    rid = _seed_rec(state.session_id)
    with patch(
        "backend.engine.feedback_service.interpret_feedback",
        return_value={
            "updates": [
                {"slot": "style", "operation": "replace", "value": "casual", "source": "inferred"},
                {
                    "slot": "excluded_ids",
                    "operation": "add",
                    "value": ["p1"],
                    "source": "explicit",
                },
            ],
            "should_refine": True,
            "exclude_product_ids": ["p1"],
            "reason": "too_formal_nl",
        },
    ) as mocked:
        service = MagicMock()
        service.recommend.return_value = {
            "session_id": state.session_id,
            "message": "here are casual options",
            "products": [],
            "outfits": [],
            "session": state.snapshot(),
            "recommendation_id": "rec_follow",
            "action": "search",
        }
        out = submit_feedback(
            store,
            service,
            {
                "session_id": state.session_id,
                "session_token": token,
                "recommendation_id": rid,
                "state_version": state.state_version,
                "idempotency_key": "nl1",
                "scope": "product",
                "product_id": "p1",
                "signal_type": "thumbs",
                "rating": 1,
                "comment": "too formal for a picnic",
                "apply_to_session": True,
                "request_refinement": True,
            },
        )
    mocked.assert_called_once()
    assert out["applied"] is True
    assert state.scalar("style") == "casual"
    assert "p1" in state.excluded_ids
    service.recommend.assert_called_once()
