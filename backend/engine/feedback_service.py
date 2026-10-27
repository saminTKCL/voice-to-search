from __future__ import annotations

import logging
from typing import Any, Optional

from backend.engine import feedback_store
from backend.engine.feedback_interpret import interpret_feedback
from backend.engine.pipeline import RecommendationService
from backend.engine.session import SessionState, SessionStore

logger = logging.getLogger(__name__)


class FeedbackError(Exception):
    def __init__(self, status: int, detail: str) -> None:
        self.status = status
        self.detail = detail
        super().__init__(detail)


def record_impressions(
    sessions: SessionStore,
    *,
    recommendation_id: str,
    session_id: str,
    session_token: str,
    product_ids: list[str],
    outfit_ids: list[str] | None = None,
) -> dict[str, Any]:
    state = sessions.verify(session_id, session_token)
    if state is None:
        raise FeedbackError(401, "invalid session credentials")
    event = feedback_store.get_recommendation_event(recommendation_id)
    if not event or event["session_id"] != session_id:
        raise FeedbackError(404, "recommendation not found for session")
    returned = feedback_store.list_returned_product_ids(recommendation_id)
    allowed = [p for p in product_ids if p in returned]
    rejected = [p for p in product_ids if p not in returned]
    n = feedback_store.mark_displayed(recommendation_id, allowed)
    return {
        "recommendation_id": recommendation_id,
        "displayed_marked": n,
        "rejected_product_ids": rejected,
    }


def submit_feedback(
    sessions: SessionStore,
    service: RecommendationService,
    body: dict[str, Any],
) -> dict[str, Any]:
    session_id = body.get("session_id") or ""
    token = body.get("session_token") or ""
    state = sessions.verify(session_id, token)
    if state is None:
        raise FeedbackError(401, "invalid session credentials")

    recommendation_id = body.get("recommendation_id") or ""
    event = feedback_store.get_recommendation_event(recommendation_id)
    if not event or event["session_id"] != session_id:
        raise FeedbackError(404, "recommendation not found for session")

    idem = body.get("idempotency_key")
    existing = feedback_store.get_existing_by_idempotency(session_id, idem)
    if existing:
        return {
            "feedback_id": existing["feedback_id"],
            "idempotent_replay": True,
            "applied": bool(existing.get("applied")),
            "apply_reason": existing.get("apply_reason"),
            "follow_up_recommendation": None,
        }

    scope = body.get("scope") or "product"
    returned = feedback_store.list_returned_product_ids(recommendation_id)
    displayed = feedback_store.list_displayed_product_ids(recommendation_id)
    # Once any impression exists for this rec, prefer displayed targets
    require_displayed = bool(displayed)

    def _ok_product(pid: Optional[str]) -> bool:
        if not pid or pid not in returned:
            return False
        if require_displayed and pid not in displayed:
            return False
        return True

    if scope == "product":
        pid = body.get("product_id")
        if not _ok_product(pid):
            raise FeedbackError(400, "product not returned in this recommendation")
    elif scope == "preference":
        a, b = body.get("preferred_product_id"), body.get("less_preferred_product_id")
        if not _ok_product(a) or not _ok_product(b):
            raise FeedbackError(400, "pairwise products must both have been returned")
    elif scope == "outfit":
        oid = body.get("outfit_id")
        if not oid:
            raise FeedbackError(400, "outfit_id required")
        outfits = feedback_store.list_returned_outfit_ids(recommendation_id)
        if outfits and oid not in outfits:
            raise FeedbackError(400, "outfit not returned in this recommendation")
    else:
        raise FeedbackError(400, "invalid scope")

    # Persist evidence first
    client_version = body.get("state_version")
    apply_to_session = bool(body.get("apply_to_session", True))
    request_refinement = bool(body.get("request_refinement", False))

    row_base = {
        "session_id": session_id,
        "recommendation_id": recommendation_id,
        "signal_type": body.get("signal_type") or "thumbs",
        "rating": body.get("rating"),
        "reasons": body.get("reasons") or [],
        "comment": body.get("comment"),
        "state_version": client_version,
        "applied": 0,
        "apply_reason": None,
        "idempotency_key": idem,
    }

    if scope == "product":
        feedback_id = feedback_store.insert_product_feedback(
            {
                **row_base,
                "product_id": body["product_id"],
                "item_id": body.get("item_id"),
                "outfit_id": body.get("outfit_id"),
            }
        )
        table = "product_feedback"
        feedback_store.mark_interacted(recommendation_id, [body["product_id"]])
    elif scope == "outfit":
        feedback_id = feedback_store.insert_outfit_feedback(
            {**row_base, "outfit_id": body["outfit_id"]}
        )
        table = "outfit_feedback"
    else:
        feedback_id = feedback_store.insert_preference_feedback(
            {
                **row_base,
                "preferred_product_id": body["preferred_product_id"],
                "less_preferred_product_id": body["less_preferred_product_id"],
            }
        )
        table = "preference_feedback"
        feedback_store.mark_interacted(
            recommendation_id,
            [body["preferred_product_id"], body["less_preferred_product_id"]],
        )

    applied = False
    apply_reason = "not_requested"
    follow_up = None
    applied_ops: list[Any] = []

    if apply_to_session:
        if client_version is not None and int(client_version) != int(state.state_version):
            apply_reason = "stale_state"
            feedback_store.update_feedback_applied(table, feedback_id, False, apply_reason)
        else:
            interpretation = interpret_feedback(
                state,
                {
                    "scope": scope,
                    "product_id": body.get("product_id"),
                    "outfit_id": body.get("outfit_id"),
                    "item_id": body.get("item_id"),
                    "signal_type": row_base["signal_type"],
                    "rating": row_base["rating"],
                    "reasons": row_base["reasons"],
                    "comment": row_base["comment"],
                    "preferred_product_id": body.get("preferred_product_id"),
                    "less_preferred_product_id": body.get("less_preferred_product_id"),
                },
                request_refinement=request_refinement,
            )
            updates = interpretation.get("updates") or []
            if updates:
                rejected = state.apply_operations(updates)
                if rejected:
                    logger.info("feedback ops rejected: %s", rejected)
                state.commit_integrity()
                applied_ops = updates
                applied = True
                apply_reason = interpretation.get("reason") or "applied"
            else:
                apply_reason = interpretation.get("reason") or "no_ops"

            should_refine = bool(interpretation.get("should_refine"))
            feedback_store.update_feedback_applied(table, feedback_id, applied, apply_reason)

            if should_refine:
                follow_up = service.recommend(
                    _refine_message(body, interpretation),
                    session_id=session_id,
                )
    else:
        feedback_store.update_feedback_applied(table, feedback_id, False, "apply_to_session_false")

    return {
        "feedback_id": feedback_id,
        "idempotent_replay": False,
        "applied": applied,
        "apply_reason": apply_reason,
        "applied_session_ops": applied_ops,
        "follow_up_recommendation": follow_up,
    }


def _refine_message(body: dict[str, Any], interpretation: dict[str, Any]) -> str:
    reasons = body.get("reasons") or []
    comment = body.get("comment") or ""
    bits = ["Please refine based on my feedback."]
    if reasons:
        bits.append("Reasons: " + ", ".join(str(r) for r in reasons))
    if comment:
        bits.append(comment)
    if interpretation.get("reason"):
        bits.append(f"({interpretation['reason']})")
    return " ".join(bits)
