"""Grounded assistant suggestions + correction application + relationship helpers."""
from __future__ import annotations

import logging
import uuid
from typing import Any, Optional

from backend.engine.session import SessionState

logger = logging.getLogger(__name__)

RELATIONSHIPS = {
    "equivalent",
    "substitute",
    "complement",
    "related",
    "unrelated",
}
SUBSTITUTE_OK = {"equivalent", "substitute"}


def new_suggestion_id() -> str:
    return f"suggestion_{uuid.uuid4().hex[:10]}"


def register_suggestions(
    session: SessionState,
    labels: list[str],
    *,
    source: str = "llm",
    relationship: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Mint stable IDs for proposed alternative labels; skip rejected repeats blindly."""
    if not hasattr(session, "assistant_suggestions") or session.assistant_suggestions is None:
        session.assistant_suggestions = []
    if not hasattr(session, "rejected_suggestions") or session.rejected_suggestions is None:
        session.rejected_suggestions = []

    rejected_labels = {
        str(r.get("label") or "").strip().lower()
        for r in session.rejected_suggestions
        if r.get("label")
    }
    goal = session.shopping_goal
    out: list[dict[str, Any]] = []
    existing_labels = {
        str(s.get("label") or "").strip().lower()
        for s in session.assistant_suggestions
        if not s.get("rejected")
    }
    for lab in labels:
        if not lab or not str(lab).strip():
            continue
        key = str(lab).strip()
        if key.lower() in rejected_labels:
            # Do not blindly re-register; caller may re-evaluate with new evidence
            continue
        if key.lower() in existing_labels:
            for s in session.assistant_suggestions:
                if str(s.get("label") or "").strip().lower() == key.lower() and not s.get(
                    "rejected"
                ):
                    out.append(s)
            continue
        row = {
            "suggestion_id": new_suggestion_id(),
            "label": key,
            "relationship": relationship,
            "source": source,
            "goal_id": goal.goal_id if goal else None,
            "requested_garment_at_time": session.requested_garment,
            "rejected": False,
        }
        session.assistant_suggestions.append(row)
        existing_labels.add(key.lower())
        out.append(row)
    return out


def get_suggestion(session: SessionState, suggestion_id: str) -> Optional[dict[str, Any]]:
    for s in getattr(session, "assistant_suggestions", None) or []:
        if s.get("suggestion_id") == suggestion_id:
            return s
    return None


def apply_corrections_and_rejects(
    session: SessionState,
    data: dict[str, Any],
    updates: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Validate correction target_ids; apply reject_suggestion ops.
    Invalid/ambiguous targets → no unrelated mutation (keep updates that are not rejects).
    Returns (filtered_updates, correction_trace).
    """
    correction = data.get("correction") if isinstance(data.get("correction"), dict) else None
    reject_ops = [
        u
        for u in updates
        if isinstance(u, dict) and u.get("operation") == "reject_suggestion"
    ]
    other_updates = [
        u
        for u in updates
        if not (isinstance(u, dict) and u.get("operation") == "reject_suggestion")
    ]

    trace: dict[str, Any] = {
        "correction": correction,
        "rejected_ids": [],
        "applied": False,
        "reason": None,
    }

    if not correction and not reject_ops:
        return updates, trace

    target_type = str((correction or {}).get("target_type") or "assistant_suggestion")
    target_ids = list((correction or {}).get("target_ids") or [])
    for op in reject_ops:
        tid = op.get("target_id") or op.get("value")
        if tid and tid not in target_ids:
            target_ids.append(str(tid))

    if not target_ids:
        # Ambiguous — do not mutate request via correction path
        trace["reason"] = "ambiguous_referent"
        # Still allow concurrent non-reject updates (compound new request)
        return other_updates, trace

    if target_type == "assistant_suggestion":
        valid: list[str] = []
        for tid in target_ids:
            sug = get_suggestion(session, str(tid))
            if sug and not sug.get("rejected"):
                valid.append(str(tid))
        if not valid:
            trace["reason"] = "invalid_suggestion_ids"
            return other_updates, trace
        for tid in valid:
            _reject_suggestion_id(session, tid)
            trace["rejected_ids"].append(tid)
        trace["applied"] = True
        # Preserve original request: strip garment remaps that would rewrite intent
        # unless other_updates intentionally change garment (compound new request)
        return other_updates, trace

    if target_type == "shown_products":
        for tid in target_ids:
            if tid in session.shown_ids and tid not in session.excluded_ids:
                session.excluded_ids.append(str(tid))
                trace["rejected_ids"].append(str(tid))
        trace["applied"] = bool(trace["rejected_ids"])
        return other_updates, trace

    if target_type == "pending_offer":
        if session.pending_offer and not session.pending_offer.consumed:
            session.invalidate_offer("correction_rejected_offer")
            trace["applied"] = True
        return other_updates, trace

    if target_type == "original_request":
        # Intentional request correction — allow garment updates through
        trace["applied"] = True
        trace["reason"] = "original_request_update"
        return updates if updates else other_updates, trace

    if target_type == "outfit_item":
        trace["applied"] = True
        return other_updates, trace

    trace["reason"] = "unknown_target_type"
    return other_updates, trace


def _reject_suggestion_id(session: SessionState, suggestion_id: str) -> None:
    sug = get_suggestion(session, suggestion_id)
    if not sug:
        return
    sug["rejected"] = True
    label = str(sug.get("label") or "")
    if not hasattr(session, "rejected_suggestions") or session.rejected_suggestions is None:
        session.rejected_suggestions = []
    session.rejected_suggestions.append(
        {
            "suggestion_id": suggestion_id,
            "label": label,
            "requested_garment_at_time": sug.get("requested_garment_at_time"),
            "goal_id": sug.get("goal_id"),
        }
    )
    # Clear from exploratory broader candidates
    if label and session.pending_broader_candidates:
        session.pending_broader_candidates = [
            c for c in session.pending_broader_candidates if str(c) != label
        ]
    # Invalidate pending substitute offer if it proposes this label
    offer = session.pending_offer
    if offer and not offer.consumed:
        change = offer.proposed_change or {}
        if change.get("slot") == "garment" and str(change.get("value") or "") == label:
            session.invalidate_offer("suggestion_rejected")


def label_was_rejected(session: SessionState, label: str) -> bool:
    key = str(label or "").strip().lower()
    for r in getattr(session, "rejected_suggestions", None) or []:
        if str(r.get("label") or "").strip().lower() == key:
            return True
    return False


def normalize_relationship(raw: Any) -> str:
    r = str(raw or "unrelated").strip().lower()
    return r if r in RELATIONSHIPS else "unrelated"
