from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

from backend.engine.session import OutfitItem, SessionState

logger = logging.getLogger(__name__)

GOAL_STATUSES = {"active", "incomplete", "complete", "blocked", "abandoned", "unresolved"}
GOAL_INTENTS = {"continue", "refine", "replace"}
OUTCOMES = {"completed", "partially_fulfilled", "blocked", "unresolved"}


@dataclass
class ItemEvidence:
    """Provenance tiers — displayed is not a like."""

    displayed: list[str] = field(default_factory=list)
    qualified: list[str] = field(default_factory=list)
    selected: list[str] = field(default_factory=list)
    positive_feedback: list[str] = field(default_factory=list)
    negative_feedback: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "displayed": list(self.displayed),
            "qualified": list(self.qualified),
            "selected": list(self.selected),
            "positive_feedback": list(self.positive_feedback),
            "negative_feedback": list(self.negative_feedback),
        }

    @classmethod
    def from_dict(cls, data: Any) -> "ItemEvidence":
        if not isinstance(data, dict):
            return cls()
        return cls(
            displayed=[str(x) for x in (data.get("displayed") or [])],
            qualified=[str(x) for x in (data.get("qualified") or [])],
            selected=[str(x) for x in (data.get("selected") or [])],
            positive_feedback=[str(x) for x in (data.get("positive_feedback") or [])],
            negative_feedback=[str(x) for x in (data.get("negative_feedback") or [])],
        )

    def merge_ids(self, tier: str, ids: list[str], *, max_keep: int = 24) -> None:
        bucket = getattr(self, tier, None)
        if bucket is None or not isinstance(bucket, list):
            return
        for pid in ids:
            if pid and pid not in bucket:
                bucket.append(pid)
        if len(bucket) > max_keep:
            setattr(self, tier, bucket[-max_keep:])

    def revalidation_ids(self) -> list[str]:
        """Candidates to re-inject for revalidation — never treated as likes."""
        out: list[str] = []
        for pid in self.selected + self.positive_feedback + self.qualified + self.displayed:
            if pid and pid not in out and pid not in self.negative_feedback:
                out.append(pid)
        return out


@dataclass
class ShoppingGoal:
    goal_id: str
    goal_version: int = 1
    type: str = "single_item"
    status: str = "active"
    item_ids: list[str] = field(default_factory=list)
    aesthetic: dict[str, Any] = field(default_factory=dict)
    search_attempt_id: Optional[str] = None
    # Bumps when requirements/preferences that affect search change — not on display/logging
    preference_revision: int = 0
    # Which item_ids need joint evaluation (empty ⇒ all independent)
    coordination_groups: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_id": self.goal_id,
            "goal_version": self.goal_version,
            "type": self.type,
            "status": self.status,
            "item_ids": list(self.item_ids),
            "aesthetic": dict(self.aesthetic),
            "search_attempt_id": self.search_attempt_id,
            "preference_revision": self.preference_revision,
            "coordination_groups": [dict(g) for g in self.coordination_groups],
        }

    @classmethod
    def from_dict(cls, data: Any) -> Optional["ShoppingGoal"]:
        if not isinstance(data, dict) or not data.get("goal_id"):
            return None
        status = str(data.get("status") or "active")
        if status not in GOAL_STATUSES:
            status = "active"
        groups = []
        for g in data.get("coordination_groups") or []:
            if isinstance(g, dict) and g.get("item_ids"):
                groups.append(
                    {
                        "group_id": str(g.get("group_id") or "cg"),
                        "item_ids": [str(x) for x in g["item_ids"]],
                    }
                )
        return cls(
            goal_id=str(data["goal_id"]),
            goal_version=int(data.get("goal_version") or 1),
            type=str(data.get("type") or "single_item"),
            status=status,
            item_ids=[str(x) for x in (data.get("item_ids") or [])],
            aesthetic=dict(data.get("aesthetic") or {}),
            search_attempt_id=data.get("search_attempt_id"),
            preference_revision=int(data.get("preference_revision") or 0),
            coordination_groups=groups,
        )

    def bump(self) -> None:
        self.goal_version += 1

    def bump_preference_revision(self) -> None:
        self.preference_revision += 1


def new_goal_id() -> str:
    return f"goal_{uuid.uuid4().hex[:12]}"


def new_attempt_id() -> str:
    return f"att_{uuid.uuid4().hex[:10]}"


def sync_shopping_goal(
    session: SessionState,
    *,
    goal_intent: Optional[str] = None,
    aesthetic_updates: Optional[dict[str, Any]] = None,
) -> ShoppingGoal:
    """
    Keep ShoppingGoal aligned with requirements. Search failure must not erase it.
    Occasion change alone does not replace the goal — only goal_intent=replace (or reset).
    """
    intent = (goal_intent or "continue").lower()
    if intent not in GOAL_INTENTS:
        intent = "continue"

    existing = session.shopping_goal
    if intent == "replace" or (existing and existing.status == "abandoned"):
        goal = ShoppingGoal(
            goal_id=new_goal_id(),
            goal_version=1,
            type=_goal_type(session),
            status="active",
            item_ids=[it.item_id for it in session.outfit_items]
            if session.outfit_items
            else [],
            aesthetic=dict(aesthetic_updates or {}),
            preference_revision=0,
        )
        if existing and intent == "replace":
            existing.status = "abandoned"
            session.prior_goals = (session.prior_goals or []) + [existing.to_dict()]
        session.shopping_goal = goal
        # Stale recovery from prior goal must not carry over
        session.invalidate_offer("goal_replaced")
        session.last_catalog_resolution = None
        session.search_interpretation = None
        session.pending_broader_candidates = []
        session.recovery_history = []
        session.assistant_suggestions = []
        session.last_per_item_outcomes = []
        session.last_combination_judge_invoked = False
        return goal

    if existing is None:
        goal = ShoppingGoal(
            goal_id=new_goal_id(),
            type=_goal_type(session),
            status="active",
            item_ids=[it.item_id for it in session.outfit_items]
            if session.outfit_items
            else [],
            aesthetic=dict(aesthetic_updates or {}),
            preference_revision=0,
            coordination_groups=[dict(g) for g in (session.coordination_groups or [])],
        )
        session.shopping_goal = goal
        return goal

    # continue / refine — update type and item_ids without clearing aesthetic unless replaced
    existing.type = _goal_type(session)
    if session.outfit_items:
        existing.item_ids = [it.item_id for it in session.outfit_items]
    elif existing.type == "single_item":
        existing.item_ids = []
    existing.coordination_groups = [dict(g) for g in (session.coordination_groups or [])]
    if aesthetic_updates:
        for k, v in aesthetic_updates.items():
            existing.aesthetic[k] = v
        existing.bump()
        existing.bump_preference_revision()
    if intent == "refine":
        existing.bump()
        existing.bump_preference_revision()
    if existing.status in {"complete", "abandoned"}:
        existing.status = "active"
    session.shopping_goal = existing
    return existing


def _goal_type(session: SessionState) -> str:
    if session.recommendation_mode == "outfit" and session.outfit_items:
        return "outfit"
    if session.recommendation_mode == "multiple_independent_items" and session.outfit_items:
        return "multiple_independent_items"
    if session.outfit_items and session.coordination_groups:
        return "outfit" if session.recommendation_mode == "outfit" else "mixed"
    if session.outfit_items and session.recommendation_mode != "single_item":
        return session.recommendation_mode or "multiple_independent_items"
    return session.recommendation_mode or "single_item"


def sync_coordination_groups(session: SessionState) -> None:
    """Keep goal.coordination_groups aligned with session groups."""
    goal = session.shopping_goal
    if goal is None:
        return
    goal.coordination_groups = [dict(g) for g in (session.coordination_groups or [])]


def grouped_item_ids(session: SessionState) -> set[str]:
    out: set[str] = set()
    for g in session.coordination_groups or []:
        for iid in g.get("item_ids") or []:
            out.add(str(iid))
    return out


def independent_item_ids(session: SessionState) -> list[str]:
    grouped = grouped_item_ids(session)
    return [it.item_id for it in session.outfit_items if it.item_id not in grouped]


def compute_multi_item_outcome(
    session: SessionState,
    *,
    per_item_outcomes: list[dict[str, Any]],
    combination_judge_invoked: bool = False,
    coordination_group_outcomes: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """
    Per-item fulfillment ≠ overall goal fulfillment.
    Overall completed only if all requested items fulfilled (+ combo judge if grouped).
    """
    goal = session.shopping_goal
    fulfilled = [r for r in per_item_outcomes if r.get("status") == "fulfilled"]
    failed = [r for r in per_item_outcomes if r.get("status") != "fulfilled"]
    group_ok = True
    if combination_judge_invoked and coordination_group_outcomes:
        group_ok = all(g.get("status") == "fulfilled" for g in coordination_group_outcomes)

    if per_item_outcomes and not failed and group_ok:
        outcome = "completed"
        status = "complete"
    elif fulfilled:
        outcome = "partially_fulfilled"
        status = "incomplete"
    elif failed:
        outcome = "blocked"
        status = "blocked"
    else:
        outcome = "unresolved"
        status = "unresolved"

    if goal is not None:
        goal.status = status

    result = {
        "goal_id": goal.goal_id if goal else None,
        "outcome": outcome,
        "status": status,
        "per_item_outcomes": list(per_item_outcomes),
        "combination_judge_invoked": bool(combination_judge_invoked),
        "coordination_group_outcomes": list(coordination_group_outcomes or []),
        "requirements_met": [r["item_id"] for r in fulfilled if r.get("item_id")],
        "requirements_unmet": [r["item_id"] for r in failed if r.get("item_id")],
    }
    session.last_goal_outcome = result
    session.last_per_item_outcomes = list(per_item_outcomes)
    session.last_combination_judge_invoked = bool(combination_judge_invoked)
    return result


def ensure_item_evidence(item: OutfitItem) -> ItemEvidence:
    if item.evidence is None:
        # Migrate legacy anchor_candidate_ids into displayed/qualified-neutral pool
        ev = ItemEvidence()
        if item.anchor_candidate_ids:
            ev.displayed = list(item.anchor_candidate_ids)
        item.evidence = ev
    elif isinstance(item.evidence, dict):
        item.evidence = ItemEvidence.from_dict(item.evidence)
    return item.evidence  # type: ignore[return-value]


def merge_search_evidence(
    session: SessionState,
    *,
    per_item_strong: dict[str, list[str]],
    displayed_by_item: dict[str, list[str]],
) -> None:
    """Update provenance tiers after a search. Displayed ≠ liked."""
    for item in session.outfit_items:
        ev = ensure_item_evidence(item)
        strong_ids = per_item_strong.get(item.item_id) or []
        shown = displayed_by_item.get(item.item_id) or []
        if strong_ids:
            ev.merge_ids("qualified", strong_ids)
        if shown:
            ev.merge_ids("displayed", shown)
        # Keep legacy field as union of revalidation ids for older callers
        item.anchor_candidate_ids = ev.revalidation_ids()


def compute_goal_outcome(
    session: SessionState,
    *,
    complete_outfit: bool,
    partial_products: bool,
    failure_stages: Optional[dict[str, Any]] = None,
    requirements_met: Optional[list[str]] = None,
    requirements_unmet: Optional[list[str]] = None,
) -> dict[str, Any]:
    goal = session.shopping_goal
    failure_stages = failure_stages or {}
    met = list(requirements_met or [])
    unmet = list(requirements_unmet or [])

    if goal and goal.type == "outfit" and session.outfit_items:
        if complete_outfit and not unmet:
            outcome = "completed"
            status = "complete"
        elif partial_products or met:
            outcome = "partially_fulfilled"
            status = "incomplete"
        elif failure_stages:
            outcome = "blocked"
            status = "blocked"
        else:
            outcome = "unresolved"
            status = "unresolved"
    elif complete_outfit or (met and not unmet and not failure_stages):
        outcome = "completed"
        status = "complete"
    elif partial_products:
        outcome = "partially_fulfilled"
        status = "incomplete"
    elif failure_stages:
        outcome = "blocked"
        status = "blocked"
    else:
        outcome = "unresolved"
        status = "unresolved"

    if goal:
        if outcome != "completed" or goal.status != "abandoned":
            goal.status = status
        attempt = goal.search_attempt_id
    else:
        attempt = None

    return {
        "goal_id": goal.goal_id if goal else None,
        "goal_version": goal.goal_version if goal else None,
        "outcome": outcome,
        "requirements_met": met,
        "requirements_unmet": unmet,
        "failure_stages": failure_stages,
        "search_attempt_id": attempt,
        "search_fingerprint": session.last_search_fingerprint,
    }


def validate_recovery_action(
    session: SessionState,
    change: dict[str, Any],
    *,
    catalog_categories: Optional[set[str]] = None,
    authorized: bool = False,
    offer: Any = None,
) -> dict[str, Any]:
    """
    Universal invariants before applying a recovery/constraint change.
    Goal-bound: goal_id + preference_revision when offer binding is present.
    """
    if not authorized:
        return {"ok": False, "reason": "not_authorized"}
    if not isinstance(change, dict) or not change.get("slot"):
        return {"ok": False, "reason": "invalid_schema"}
    op = change.get("operation")
    if op not in {"add", "replace", "remove"}:
        return {"ok": False, "reason": "bad_operation"}

    goal = session.shopping_goal
    if offer is not None:
        offer_goal = getattr(offer, "goal_id", None) or (offer.get("goal_id") if isinstance(offer, dict) else None)
        if offer_goal and goal and offer_goal != goal.goal_id:
            return {"ok": False, "reason": "stale_goal"}
        pref = getattr(offer, "goal_preference_revision", None)
        if pref is None and isinstance(offer, dict):
            pref = offer.get("goal_preference_revision")
        if pref is not None and goal is not None:
            if int(pref) != int(getattr(goal, "preference_revision", 0) or 0):
                return {"ok": False, "reason": "preference_revision_mismatch"}
        req_at = getattr(offer, "requested_garment_at_offer", None)
        if req_at is None and isinstance(offer, dict):
            req_at = offer.get("requested_garment_at_offer")
        if req_at and session.requested_garment and str(req_at) != str(session.requested_garment):
            # Scoped alternative auth may keep original request while garment slot changes
            auth = session.authorized_alternative if isinstance(session.authorized_alternative, dict) else {}
            if auth.get("status") != "accepted" or str(auth.get("original_requirement") or "") != str(req_at):
                return {"ok": False, "reason": "garment_mismatch"}

    scope = change.get("scope") or "global"
    item_id = change.get("item_id")
    if scope == "item":
        if not item_id or not session.get_item(str(item_id)):
            return {"ok": False, "reason": "unknown_item"}
        # Continuity: other items must remain present
        if session.shopping_goal and session.shopping_goal.item_ids:
            if str(item_id) not in session.shopping_goal.item_ids and str(item_id) not in {
                i.item_id for i in session.outfit_items
            }:
                return {"ok": False, "reason": "item_not_in_goal"}

    if change.get("slot") == "garment" and op == "replace" and change.get("value"):
        if catalog_categories is not None:
            val = str(change["value"])
            if val not in catalog_categories:
                # Allow if resolver would map — soft check: reject empty
                if not val.strip():
                    return {"ok": False, "reason": "empty_garment"}

    if change.get("slot") == "eligible_categories" and op == "replace":
        vals = change.get("value") or []
        if not isinstance(vals, list) or not vals:
            return {"ok": False, "reason": "empty_categories"}
        if catalog_categories is not None:
            unknown = [c for c in vals if c not in catalog_categories]
            if unknown:
                return {"ok": False, "reason": "categories_not_in_catalog", "unknown": unknown}

    return {"ok": True, "reason": None}


def mark_feedback_on_item(
    session: SessionState,
    product_id: str,
    *,
    positive: bool,
    item_id: Optional[str] = None,
) -> None:
    targets = [session.get_item(item_id)] if item_id else session.outfit_items
    for item in targets:
        if item is None:
            continue
        ev = ensure_item_evidence(item)
        if positive:
            ev.merge_ids("positive_feedback", [product_id])
            if product_id in ev.negative_feedback:
                ev.negative_feedback = [x for x in ev.negative_feedback if x != product_id]
        else:
            ev.merge_ids("negative_feedback", [product_id])
        item.anchor_candidate_ids = ev.revalidation_ids()
