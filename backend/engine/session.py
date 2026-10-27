from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Optional


SLOT_NAMES = (
    "occasion",
    "audience",
    "garment",
    "color",
    "style",
    "budget_max",
    "brand",
    "visual_notes",
    "language",
    "eligible_categories",
)

RECOMMENDATION_MODES = (
    "single_item",
    "alternatives",
    "comparison",
    "outfit",
    "multiple_independent_items",
)


@dataclass
class SlotValue:
    """Resolved or uncertain slot. Provenance (source) is separate from uncertainty."""

    value: Any = None
    source: Optional[str] = None  # explicit | inferred | assumption
    status: str = "known"  # known | ambiguous | unknown
    candidates: list[Any] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "source": self.source,
            "status": self.status,
            "candidates": list(self.candidates),
        }

    @classmethod
    def from_dict(cls, data: Any) -> "SlotValue":
        if data is None:
            return cls()
        if isinstance(data, SlotValue):
            return data
        if not isinstance(data, dict):
            return cls(value=data, source="explicit", status="known")
        return cls(
            value=data.get("value"),
            source=data.get("source"),
            status=str(data.get("status") or ("known" if data.get("value") is not None else "unknown")),
            candidates=list(data.get("candidates") or []),
        )


@dataclass
class OutfitItem:
    """Independent requirement within a shopping goal (stable item_id)."""

    item_id: str
    role: str = "item"
    garment: Optional[str] = None
    style: Optional[str] = None
    color: Optional[str] = None
    eligible_categories: list[str] = field(default_factory=list)
    status: str = "known"  # known | ambiguous | unknown
    candidates: list[Any] = field(default_factory=list)
    source: Optional[str] = None
    # Legacy revalidation id list (derived from evidence.revalidation_ids)
    anchor_candidate_ids: list[str] = field(default_factory=list)
    # Provenance tiers: displayed / qualified / selected / feedback (not likes by display alone)
    evidence: Optional[Any] = None

    def to_dict(self) -> dict[str, Any]:
        ev = self.evidence
        if ev is not None and hasattr(ev, "to_dict"):
            ev_out = ev.to_dict()
        elif isinstance(ev, dict):
            ev_out = ev
        else:
            ev_out = None
        return {
            "item_id": self.item_id,
            "role": self.role,
            "garment": self.garment,
            "style": self.style,
            "color": self.color,
            "eligible_categories": list(self.eligible_categories),
            "status": self.status,
            "candidates": list(self.candidates),
            "source": self.source,
            "anchor_candidate_ids": list(self.anchor_candidate_ids),
            "evidence": ev_out,
        }

    @classmethod
    def from_dict(cls, data: Any) -> Optional["OutfitItem"]:
        if not isinstance(data, dict) or not data.get("item_id"):
            return None
        from backend.engine.shopping_goal import ItemEvidence

        ev_raw = data.get("evidence")
        evidence = ItemEvidence.from_dict(ev_raw) if ev_raw else None
        anchors = [str(x) for x in (data.get("anchor_candidate_ids") or [])]
        if evidence is None and anchors:
            evidence = ItemEvidence(displayed=list(anchors))
        return cls(
            item_id=str(data["item_id"]),
            role=str(data.get("role") or "item"),
            garment=data.get("garment"),
            style=data.get("style"),
            color=data.get("color"),
            eligible_categories=list(data.get("eligible_categories") or []),
            status=str(data.get("status") or "known"),
            candidates=list(data.get("candidates") or []),
            source=data.get("source"),
            anchor_candidate_ids=anchors,
            evidence=evidence,
        )


RECOVERY_TXN_STATUSES = {
    "proposed",
    "accepted",
    "applied",
    "evaluated",
    "succeeded",
    "failed",
    "declined",
    "invalidated",
}
RECOVERY_HISTORY_MAX = 12


@dataclass
class PendingOffer:
    """Goal-bound recovery offer — one-shot transaction with evidence gate."""

    offer_id: str
    type: str = "constraint_relaxation"
    proposed_change: dict[str, Any] = field(default_factory=dict)
    failure_stage: Optional[str] = None
    expected_search_change: Optional[str] = None
    evidence: dict[str, Any] = field(default_factory=dict)
    state_version: int = 0
    search_fingerprint_before: Optional[str] = None
    requires_confirmation: bool = True
    consumed: bool = False
    prompt: Optional[str] = None
    # Goal-bound evidence-gated contract
    goal_id: Optional[str] = None
    goal_preference_revision: int = 0
    requested_garment_at_offer: Optional[str] = None
    catalog_status_at_offer: Optional[str] = None
    recovery_class: str = "constraint_relaxation"
    change_key: Optional[str] = None
    evidence_gate: dict[str, Any] = field(default_factory=dict)
    txn_status: str = "proposed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "offer_id": self.offer_id,
            "type": self.type,
            "proposed_change": dict(self.proposed_change),
            "failure_stage": self.failure_stage,
            "expected_search_change": self.expected_search_change,
            "evidence": dict(self.evidence),
            "state_version": self.state_version,
            "search_fingerprint_before": self.search_fingerprint_before,
            "requires_confirmation": self.requires_confirmation,
            "consumed": self.consumed,
            "prompt": self.prompt,
            "goal_id": self.goal_id,
            "goal_preference_revision": self.goal_preference_revision,
            "requested_garment_at_offer": self.requested_garment_at_offer,
            "catalog_status_at_offer": self.catalog_status_at_offer,
            "recovery_class": self.recovery_class,
            "change_key": self.change_key,
            "evidence_gate": dict(self.evidence_gate),
            "txn_status": self.txn_status,
        }

    @classmethod
    def from_dict(cls, data: Any) -> Optional["PendingOffer"]:
        if not isinstance(data, dict) or not data.get("offer_id"):
            return None
        txn = str(data.get("txn_status") or "proposed")
        if txn not in RECOVERY_TXN_STATUSES:
            txn = "proposed"
        return cls(
            offer_id=str(data["offer_id"]),
            type=str(data.get("type") or "constraint_relaxation"),
            proposed_change=dict(data.get("proposed_change") or {}),
            failure_stage=data.get("failure_stage"),
            expected_search_change=data.get("expected_search_change"),
            evidence=dict(data.get("evidence") or {}),
            state_version=int(data.get("state_version") or 0),
            search_fingerprint_before=data.get("search_fingerprint_before"),
            requires_confirmation=bool(data.get("requires_confirmation", True)),
            consumed=bool(data.get("consumed", False)),
            prompt=data.get("prompt"),
            goal_id=data.get("goal_id"),
            goal_preference_revision=int(data.get("goal_preference_revision") or 0),
            requested_garment_at_offer=data.get("requested_garment_at_offer"),
            catalog_status_at_offer=data.get("catalog_status_at_offer"),
            recovery_class=str(data.get("recovery_class") or data.get("type") or "constraint_relaxation"),
            change_key=data.get("change_key"),
            evidence_gate=dict(data.get("evidence_gate") or {}),
            txn_status=txn,
        )


@dataclass
class PendingQuestion:
    id: str
    type: str  # yes_no | choice | open | numeric | clarify
    slot: str
    prompt: str
    options: list[str] = field(default_factory=list)
    scope: str = "session"  # session | outfit | item
    item_id: Optional[str] = None
    required_for_search: bool = False
    created_at_version: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "slot": self.slot,
            "prompt": self.prompt,
            "options": list(self.options),
            "scope": self.scope,
            "item_id": self.item_id,
            "required_for_search": self.required_for_search,
            "created_at_version": self.created_at_version,
        }

    @classmethod
    def from_dict(cls, data: Any) -> Optional["PendingQuestion"]:
        if not data or not isinstance(data, dict):
            return None
        qid = data.get("id")
        qtype = data.get("type")
        slot = data.get("slot")
        prompt = data.get("prompt") or ""
        if not qid or not qtype or not slot:
            return None
        scope = str(data.get("scope") or "session")
        if scope not in {"session", "outfit", "item"}:
            scope = "session"
        return cls(
            id=str(qid),
            type=str(qtype),
            slot=str(slot),
            prompt=str(prompt),
            options=[str(o) for o in (data.get("options") or [])],
            scope=scope,
            item_id=str(data["item_id"]) if data.get("item_id") else None,
            required_for_search=bool(data.get("required_for_search", False)),
            created_at_version=int(data.get("created_at_version") or 0),
        )


@dataclass
class SessionState:
    session_id: str
    slots: dict[str, SlotValue] = field(default_factory=dict)
    excluded_ids: list[str] = field(default_factory=list)
    shown_ids: list[str] = field(default_factory=list)
    pending_question: Optional[PendingQuestion] = None
    working_assumption: Optional[str] = None
    question_counter: int = 0
    history: list[dict[str, str]] = field(default_factory=list)
    recommendation_mode: str = "single_item"
    outfit_items: list[OutfitItem] = field(default_factory=list)
    pending_offer: Optional[PendingOffer] = None
    state_version: int = 0
    item_counter: int = 0
    last_search_fingerprint: Optional[str] = None
    last_failure_stage: Optional[str] = None
    session_token_hash: Optional[str] = None
    # Preference slots the shopper asked the assistant to choose (not hard values)
    delegated_slots: list[str] = field(default_factory=list)
    delegated_scope: Optional[str] = None
    # Short-lived stall fingerprint for progress guard (not a permanent ban)
    last_resolved_pending_key: Optional[str] = None
    shopping_goal: Optional[Any] = None
    prior_goals: list[dict[str, Any]] = field(default_factory=list)
    last_goal_outcome: Optional[dict[str, Any]] = None
    offer_just_accepted: bool = False
    # Catalog-grounded availability: shopper intent vs search categories
    requested_garment: Optional[str] = None
    search_interpretation: Optional[dict[str, Any]] = None
    authorized_alternative: Optional[dict[str, Any]] = None
    last_catalog_resolution: Optional[dict[str, Any]] = None
    pending_broader_candidates: list[str] = field(default_factory=list)
    # Bounded per-goal recovery attempts (anti-cycle)
    recovery_history: list[dict[str, Any]] = field(default_factory=list)
    last_visual_search_description: Optional[str] = None
    # Grounded assistant suggestions for deixis / corrections
    assistant_suggestions: list[dict[str, Any]] = field(default_factory=list)
    rejected_suggestions: list[dict[str, Any]] = field(default_factory=list)
    # Which item_ids need joint outfit evaluation (empty ⇒ all independent)
    coordination_groups: list[dict[str, Any]] = field(default_factory=list)
    # Last correction / relationship / per-item outcome traces
    last_correction_trace: Optional[dict[str, Any]] = None
    last_semantic_relationships: list[dict[str, Any]] = field(default_factory=list)
    last_per_item_outcomes: list[dict[str, Any]] = field(default_factory=list)
    last_combination_judge_invoked: bool = False

    def __post_init__(self) -> None:
        for name in SLOT_NAMES:
            if name not in self.slots:
                self.slots[name] = SlotValue(status="unknown")
        if self.recommendation_mode not in RECOMMENDATION_MODES:
            self.recommendation_mode = "single_item"

    def get(self, slot: str) -> SlotValue:
        if slot not in self.slots:
            self.slots[slot] = SlotValue(status="unknown")
        return self.slots[slot]

    def scalar(self, slot: str, default: Any = None) -> Any:
        sv = self.get(slot)
        return default if sv.value is None else sv.value

    def bump_version(self) -> None:
        self.state_version += 1

    def new_item_id(self) -> str:
        self.item_counter += 1
        return f"item_{self.item_counter}"

    def get_item(self, item_id: str) -> Optional[OutfitItem]:
        for it in self.outfit_items:
            if it.item_id == item_id:
                return it
        return None

    def invalidate_offer(self, reason: str = "assumptions_changed") -> None:
        if self.pending_offer and not self.pending_offer.consumed:
            self.pending_offer.consumed = True
            self.pending_offer.txn_status = "invalidated"
            self.pending_offer.evidence = {
                **dict(self.pending_offer.evidence),
                "invalidated": reason,
            }
            # Record in history so identical change is not re-offered casually
            from backend.engine.recovery import append_recovery_history

            append_recovery_history(
                self,
                change_key=self.pending_offer.change_key
                or str(self.pending_offer.proposed_change),
                baseline_fingerprint=self.pending_offer.search_fingerprint_before,
                outcome="invalidated",
                evidence={"reason": reason},
            )
        if self.pending_question and self.pending_question.slot == "pending_offer":
            self.pending_question = None

    def decline_offer(self, reason: str = "declined") -> None:
        if self.pending_offer and not self.pending_offer.consumed:
            self.pending_offer.consumed = True
            self.pending_offer.txn_status = "declined"
            self.pending_offer.evidence = {
                **dict(self.pending_offer.evidence),
                "declined": reason,
            }
            from backend.engine.recovery import append_recovery_history

            append_recovery_history(
                self,
                change_key=self.pending_offer.change_key
                or str(self.pending_offer.proposed_change),
                baseline_fingerprint=self.pending_offer.search_fingerprint_before,
                outcome="declined",
                evidence={"reason": reason},
            )
        if self.pending_question and self.pending_question.slot == "pending_offer":
            self.pending_question = None

    def snapshot(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "slots": {k: v.to_dict() for k, v in self.slots.items()},
            "occasion": self.scalar("occasion"),
            "audience": self.scalar("audience"),
            "garment": self.scalar("garment"),
            "color": self.scalar("color"),
            "style": self.scalar("style"),
            "budget_max": self.scalar("budget_max"),
            "brand": self.scalar("brand"),
            "visual_notes": self.scalar("visual_notes"),
            "language": self.scalar("language") or "en",
            "excluded_ids": list(self.excluded_ids),
            "shown_ids": list(self.shown_ids),
            "pending_question": self.pending_question.to_dict() if self.pending_question else None,
            "working_assumption": self.working_assumption,
            "recommendation_mode": self.recommendation_mode,
            "outfit_items": [it.to_dict() for it in self.outfit_items],
            "pending_offer": self.pending_offer.to_dict() if self.pending_offer else None,
            "state_version": self.state_version,
            "last_failure_stage": self.last_failure_stage,
            "delegated_slots": list(self.delegated_slots),
            "delegated_scope": self.delegated_scope,
            "shopping_goal": self.shopping_goal.to_dict()
            if self.shopping_goal is not None and hasattr(self.shopping_goal, "to_dict")
            else self.shopping_goal,
            "last_goal_outcome": dict(self.last_goal_outcome)
            if isinstance(self.last_goal_outcome, dict)
            else self.last_goal_outcome,
            "requested_garment": self.requested_garment,
            "search_interpretation": dict(self.search_interpretation)
            if isinstance(self.search_interpretation, dict)
            else self.search_interpretation,
            "authorized_alternative": dict(self.authorized_alternative)
            if isinstance(self.authorized_alternative, dict)
            else self.authorized_alternative,
            "last_catalog_resolution": dict(self.last_catalog_resolution)
            if isinstance(self.last_catalog_resolution, dict)
            else self.last_catalog_resolution,
            "recovery_history": list(self.recovery_history[-RECOVERY_HISTORY_MAX:]),
            "goal_preference_revision": (
                getattr(self.shopping_goal, "preference_revision", 0)
                if self.shopping_goal is not None
                else 0
            ),
            "assistant_suggestions": [
                dict(s) for s in self.assistant_suggestions if not s.get("rejected")
            ],
            "rejected_suggestions": list(self.rejected_suggestions[-20:]),
            "coordination_groups": [dict(g) for g in self.coordination_groups],
            "last_correction_trace": dict(self.last_correction_trace)
            if isinstance(self.last_correction_trace, dict)
            else self.last_correction_trace,
            "last_per_item_outcomes": list(self.last_per_item_outcomes),
            "last_combination_judge_invoked": bool(self.last_combination_judge_invoked),
        }

    def apply_operations(self, updates: list[dict[str, Any]]) -> list[str]:
        """Apply structured updates. Returns list of rejected op reasons."""
        rejected: list[str] = []
        changed = False
        for raw in updates or []:
            if not isinstance(raw, dict):
                rejected.append("non_object_update")
                continue
            slot = str(raw.get("slot") or "").strip()
            op = str(raw.get("operation") or "").strip().lower()

            if slot == "recommendation_mode":
                mode = str(raw.get("value") or "single_item")
                if mode not in RECOMMENDATION_MODES:
                    rejected.append(f"bad_mode:{mode}")
                    continue
                if mode != self.recommendation_mode:
                    # Mode change may invalidate pending recovery offer
                    if self.pending_offer and not self.pending_offer.consumed:
                        self.invalidate_offer("mode_changed")
                    self.recommendation_mode = mode
                    changed = True
                continue

            if slot == "coordination_groups":
                groups = raw.get("value") if op != "remove" else []
                if not isinstance(groups, list):
                    rejected.append("bad_coordination_groups")
                    continue
                cleaned: list[dict[str, Any]] = []
                for g in groups:
                    if not isinstance(g, dict):
                        continue
                    ids = [str(x) for x in (g.get("item_ids") or []) if x]
                    if not ids:
                        continue
                    cleaned.append(
                        {
                            "group_id": str(g.get("group_id") or f"cg_{len(cleaned)+1}"),
                            "item_ids": ids,
                        }
                    )
                self.coordination_groups = cleaned
                changed = True
                continue

            if slot == "reject_suggestion" or op == "reject_suggestion":
                # Applied in converse via semantic_suggestions; skip here if already handled
                tid = raw.get("target_id") or raw.get("value")
                if tid:
                    from backend.engine.semantic_suggestions import _reject_suggestion_id

                    _reject_suggestion_id(self, str(tid))
                    changed = True
                continue

            if slot == "outfit_items":
                ok = self._apply_outfit_items_op(raw, op)
                if not ok:
                    rejected.append("bad_outfit_items")
                else:
                    changed = True
                continue

            if slot == "outfit_item":
                ok = self._apply_single_outfit_item_op(raw, op)
                if not ok:
                    rejected.append("bad_outfit_item")
                else:
                    changed = True
                continue

            if slot == "excluded_ids" or slot == "exclude_shown":
                self._apply_exclusion_op(raw, op)
                changed = True
                continue
            if slot == "reset" and op in {"add", "replace"}:
                self._reset_preferences()
                changed = True
                continue
            if slot not in SLOT_NAMES and slot not in self.slots:
                if slot not in {"working_assumption"}:
                    rejected.append(f"unknown_slot:{slot}")
                    continue
            if op not in {"add", "replace", "remove"}:
                rejected.append(f"bad_operation:{op}")
                continue
            if slot == "working_assumption":
                if op == "remove":
                    self.working_assumption = None
                else:
                    self.working_assumption = raw.get("value")
                changed = True
                continue

            sv = self.get(slot)
            source = raw.get("source")
            if source not in {None, "explicit", "inferred", "assumption"}:
                source = "inferred"
            status = raw.get("status")
            candidates = raw.get("candidates")

            if op == "remove":
                self.slots[slot] = SlotValue(status="unknown")
                changed = True
                continue

            value = raw.get("value")
            if slot == "budget_max" and value is not None:
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    rejected.append("bad_budget")
                    continue
            if slot == "audience" and value is not None:
                value = _normalize_audience(str(value))

            if op == "add" and sv.value is not None and sv.status == "known":
                if source == "explicit":
                    op = "replace"
                else:
                    rejected.append(f"add_occupied:{slot}")
                    continue

            new_status = str(status) if status else ("ambiguous" if candidates else "known")
            if new_status == "ambiguous" and not candidates and value is None:
                new_status = "unknown"
            self.slots[slot] = SlotValue(
                value=value if new_status != "ambiguous" else (value if value is not None else None),
                source=source or "explicit",
                status=new_status,
                candidates=list(candidates or (sv.candidates if new_status == "ambiguous" else [])),
            )
            if new_status == "ambiguous" and not self.slots[slot].candidates and value:
                self.slots[slot].candidates = [value]
            changed = True

        if changed:
            self.bump_version()
        return rejected

    def _apply_outfit_items_op(self, raw: dict[str, Any], op: str) -> bool:
        if op == "remove":
            self.outfit_items = []
            return True
        value = raw.get("value")
        if not isinstance(value, list):
            return False
        items: list[OutfitItem] = []
        for row in value:
            if not isinstance(row, dict):
                continue
            item_id = row.get("item_id") or self.new_item_id()
            it = OutfitItem.from_dict({**row, "item_id": item_id})
            if it:
                items.append(it)
                # keep counter ahead
                if item_id.startswith("item_"):
                    try:
                        n = int(item_id.split("_", 1)[1])
                        self.item_counter = max(self.item_counter, n)
                    except ValueError:
                        pass
        if op == "add" and self.outfit_items:
            existing = {i.item_id: i for i in self.outfit_items}
            for it in items:
                existing[it.item_id] = it
            self.outfit_items = list(existing.values())
        else:
            self.outfit_items = items
        if self.outfit_items:
            self.recommendation_mode = "outfit"
        return True

    def _apply_single_outfit_item_op(self, raw: dict[str, Any], op: str) -> bool:
        item_id = raw.get("item_id")
        if not item_id:
            return False
        if op == "remove":
            self.outfit_items = [i for i in self.outfit_items if i.item_id != item_id]
            return True
        existing = self.get_item(str(item_id))
        patch = dict(raw.get("value") or raw)
        patch["item_id"] = str(item_id)
        if existing:
            merged = existing.to_dict()
            for k, v in patch.items():
                if k in {"item_id"}:
                    continue
                if v is not None or k in raw:
                    merged[k] = v
            # field-level updates from raw
            for field_name in ("role", "garment", "style", "color", "status", "source"):
                if field_name in raw and raw[field_name] is not None:
                    merged[field_name] = raw[field_name]
            if "eligible_categories" in raw:
                merged["eligible_categories"] = list(raw["eligible_categories"] or [])
            if "candidates" in raw:
                merged["candidates"] = list(raw["candidates"] or [])
            updated = OutfitItem.from_dict(merged)
            if not updated:
                return False
            self.outfit_items = [
                updated if i.item_id == item_id else i for i in self.outfit_items
            ]
        else:
            it = OutfitItem.from_dict(patch)
            if not it:
                return False
            self.outfit_items.append(it)
        self.recommendation_mode = "outfit"
        return True

    def _apply_exclusion_op(self, raw: dict[str, Any], op: str) -> None:
        if raw.get("slot") == "exclude_shown" or raw.get("exclude_shown"):
            for pid in self.shown_ids:
                if pid not in self.excluded_ids:
                    self.excluded_ids.append(pid)
            return
        values = raw.get("value")
        if values is None:
            values = raw.get("exclude_ids") or []
        if isinstance(values, str):
            values = [values]
        for pid in values or []:
            if pid and pid not in self.excluded_ids:
                self.excluded_ids.append(pid)

    def _reset_preferences(self) -> None:
        for name in SLOT_NAMES:
            if name == "language":
                continue
            self.slots[name] = SlotValue(status="unknown")
        self.excluded_ids = []
        self.shown_ids = []
        self.pending_question = None
        self.working_assumption = None
        self.outfit_items = []
        self.pending_offer = None
        self.recommendation_mode = "single_item"
        self.last_failure_stage = None
        self.last_search_fingerprint = None

    def set_pending(self, question: Optional[PendingQuestion]) -> None:
        if question is not None and not question.created_at_version:
            question.created_at_version = self.state_version
        self.pending_question = question

    def pending_key(self) -> Optional[str]:
        pq = self.pending_question
        if not pq:
            return None
        return f"{pq.slot}|{pq.type}|{pq.scope}|{pq.item_id or ''}"

    def clear_delegation_for_slots(self, slots: list[str]) -> None:
        if not slots:
            return
        drop = {str(s) for s in slots}
        self.delegated_slots = [s for s in self.delegated_slots if s not in drop]
        if not self.delegated_slots:
            self.delegated_scope = None

    def new_question_id(self) -> str:
        self.question_counter += 1
        return f"q{self.question_counter}"

    def new_offer_id(self) -> str:
        self.question_counter += 1
        return f"off_{self.question_counter}"

    def remember_shown(self, product_ids: list[str]) -> None:
        self.shown_ids = list(product_ids)

    def commit_integrity(self) -> None:
        """
        Atomic post-turn invariant: resolved intent, pending clarification,
        and working assumption must not contradict.
        """
        if self.recommendation_mode in {
            "outfit",
            "multiple_independent_items",
        } and self.outfit_items:
            # Known multi-item goals supersede singular garment assumption
            self.working_assumption = None
            # Sync legacy garment slot from first item for UI compatibility only
            first = self.outfit_items[0]
            if first.garment and first.status == "known":
                self.slots["garment"] = SlotValue(
                    value=first.garment,
                    source=first.source or "inferred",
                    status="known",
                )
            if self.pending_question and self.pending_question.slot == "garment":
                # Item-level clarity; drop stale singular garment choice
                self.pending_question = None
            return

        g = self.get("garment")
        if g.status == "known" and g.value is not None:
            self.working_assumption = None
            g.candidates = []
            if self.pending_question and self.pending_question.slot == "garment":
                self.pending_question = None
        if self.pending_question and self.pending_question.slot == "garment":
            if self.pending_question.type == "choice" and self.pending_question.options:
                if g.status == "unknown" or (g.status == "ambiguous" and not g.candidates):
                    g.status = "ambiguous"
                    g.candidates = list(self.pending_question.options)
                    g.value = None
        if (
            self.pending_question
            and self.pending_question.slot == "garment"
            and self.pending_question.type == "choice"
            and g.status == "ambiguous"
            and g.candidates
            and not self.pending_question.options
        ):
            self.pending_question.options = list(g.candidates)

    def add_turn(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content})
        if len(self.history) > 40:
            self.history = self.history[-40:]

    def apply_update(self, update: dict[str, Any]) -> None:
        ops: list[dict[str, Any]] = []
        for key in SLOT_NAMES:
            if key in update and update[key] is not None:
                ops.append(
                    {
                        "slot": key,
                        "operation": "replace",
                        "value": update[key],
                        "source": "explicit",
                    }
                )
        if update.get("clear_budget"):
            ops.append({"slot": "budget_max", "operation": "remove"})
        if update.get("exclude_ids"):
            ops.append({"slot": "excluded_ids", "operation": "add", "value": update["exclude_ids"]})
        if update.get("exclude_shown"):
            ops.append({"slot": "exclude_shown", "operation": "add"})
        if update.get("reset"):
            ops.append({"slot": "reset", "operation": "replace", "value": True})
        self.apply_operations(ops)
        if update.get("pending_question") is None and "pending_question" in update:
            self.pending_question = None
        elif isinstance(update.get("pending_question"), dict):
            self.pending_question = PendingQuestion.from_dict(update["pending_question"])


def _normalize_audience(value: str) -> str:
    """Stable schema vocabulary for the audience slot (not slang→garment maps)."""
    v = value.strip().lower()
    mapping = {
        "men": "menswear",
        "man": "menswear",
        "mens": "menswear",
        "male": "menswear",
        "men's": "menswear",
        "menswear": "menswear",
        "women": "womenswear",
        "woman": "womenswear",
        "womens": "womenswear",
        "female": "womenswear",
        "women's": "womenswear",
        "womenswear": "womenswear",
        "kids": "kids",
        "kid": "kids",
        "child": "kids",
        "children": "kids",
        "boy": "kids",
        "boys": "kids",
        "girl": "kids",
        "girls": "kids",
        "পুরুষ": "menswear",
        "মহিলা": "womenswear",
        "নারী": "womenswear",
        "বাচ্চা": "kids",
    }
    return mapping.get(v, value)


class SessionStore:
    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}

    def get_or_create(
        self, session_id: Optional[str] = None
    ) -> tuple[SessionState, Optional[str]]:
        """
        Returns (state, plaintext_token_if_newly_issued).
        Existing sessions return (state, None) — client must retain its token.
        """
        from backend.engine.session_auth import hash_token, mint_session_token

        if session_id and session_id in self._sessions:
            return self._sessions[session_id], None
        sid = session_id or str(uuid.uuid4())
        # If client sends unknown session_id, create fresh with that id + new token
        raw = mint_session_token()
        state = SessionState(session_id=sid, session_token_hash=hash_token(raw))
        self._sessions[sid] = state
        return state, raw

    def get(self, session_id: str) -> Optional[SessionState]:
        return self._sessions.get(session_id)

    def clear(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def verify(self, session_id: str, session_token: Optional[str]) -> Optional[SessionState]:
        from backend.engine.session_auth import verify_token

        state = self._sessions.get(session_id)
        if state is None:
            return None
        if not verify_token(session_token, state.session_token_hash):
            return None
        return state
