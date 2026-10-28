from __future__ import annotations

import logging
import re
from typing import Any, Optional

from backend.engine.category_resolver import (
    equivalent_categories_from_relationships,
    resolve_to_catalog_categories,
)
from backend.engine.session import PendingQuestion, SessionState, SlotValue

logger = logging.getLogger(__name__)

_BARE_YES_RE = re.compile(
    r"^\s*(yes|y|yeah|yep|ok|okay|sure|haan|ha|ji|হ্যাঁ|হ্যা|ঠিক|আচ্ছা)\s*[.!]*\s*$",
    re.IGNORECASE,
)
# sure already included above
_BARE_NO_RE = re.compile(
    r"^\s*(no|n|nope|nah|na|না|নাহ)\s*[.!]*\s*$",
    re.IGNORECASE,
)


def sync_eligible_categories(
    session: SessionState,
    category_index: dict[str, str],
) -> None:
    """
    Catalog-aware resolver: map interpreted garment meaning onto supported
    category labels. In outfit mode, resolve per item_id (never union tops+bottoms).
    """
    if not category_index:
        return

    if session.recommendation_mode in {
        "outfit",
        "multiple_independent_items",
    } and session.outfit_items:
        for item in session.outfit_items:
            if item.status == "known" and item.garment:
                resolved = resolve_to_catalog_categories(
                    garment_value=str(item.garment),
                    candidates=None,
                    explicit_categories=None,
                    catalog_index=category_index,
                )
            else:
                resolved = resolve_to_catalog_categories(
                    garment_value=str(item.garment) if item.garment else None,
                    candidates=list(item.candidates) if item.status == "ambiguous" else None,
                    explicit_categories=list(item.eligible_categories)
                    if item.eligible_categories
                    else None,
                    catalog_index=category_index,
                )
            if resolved is not None:
                item.eligible_categories = list(resolved)
        return

    g = session.get("garment")
    garment_value = None
    candidates = None
    if g.status == "known" and g.value is not None:
        garment_value = str(g.value)
    elif session.working_assumption and g.status == "ambiguous":
        garment_value = str(session.working_assumption)
    elif g.status == "ambiguous":
        candidates = list(g.candidates or [])

    # Resolve from current garment / candidates only — never recycle stale eligible
    # labels from a previous request (that caused wrong-category search bleed).
    resolved = resolve_to_catalog_categories(
        garment_value=garment_value,
        candidates=candidates,
        explicit_categories=None,
        catalog_index=category_index,
    )
    if resolved is None:
        return
    # When shopper wording does not exact-match catalog English, honor understand
    # equivalent proposals so eligibility is not forced to [].
    if not resolved:
        equiv = equivalent_categories_from_relationships(
            getattr(session, "last_semantic_relationships", None),
            catalog_categories=list(category_index.values()),
            catalog_index=category_index,
        )
        if equiv:
            resolved = list(equiv)
    # Availability may already have installed validated categories this turn
    res = getattr(session, "last_catalog_resolution", None) or {}
    if not resolved and res.get("can_claim_available"):
        cats = list(res.get("resolved_categories") or res.get("exploratory_categories") or [])
        if cats:
            resolved = cats
    session.slots["eligible_categories"] = SlotValue(
        value=list(resolved),
        source="inferred",
        status="known" if resolved else "unknown",
        candidates=[],
    )


def _normalize_pending_resolution_payload(
    pending_resolution: Optional[dict[str, Any]],
    data: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Normalize delegated / shorthand preference_delegation into one shape."""
    pr = dict(pending_resolution) if isinstance(pending_resolution, dict) else {}
    data = data or {}
    resolution = str(pr.get("resolution") or "").strip().lower()
    delegated_slots = pr.get("delegated_slots") or data.get("preference_delegation") or []
    if isinstance(delegated_slots, str):
        delegated_slots = [delegated_slots]
    if not isinstance(delegated_slots, list):
        delegated_slots = []
    delegated_slots = [str(s) for s in delegated_slots if s]
    if resolution == "delegated" or (delegated_slots and not pr.get("resolved")):
        pr["resolution"] = "delegated"
        pr["delegated_slots"] = delegated_slots
        if data.get("delegated_scope") or pr.get("delegated_scope"):
            pr["delegated_scope"] = data.get("delegated_scope") or pr.get("delegated_scope")
        # Delegation implies resolved for the pending question when slots overlap
        pr["resolved"] = True
    return pr


def validate_pending_resolution(
    session: SessionState,
    pending_resolution: Optional[dict[str, Any]],
    user_message: Optional[str] = None,
    data: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Structurally validate the model's judgment about the pending question.
    Does not treat a pre-existing known slot value as an answer.
    """
    pending = session.pending_question
    if not pending:
        return {"resolved": False, "selected_option": None, "cleared": False}

    pr = _normalize_pending_resolution_payload(pending_resolution, data)
    qid = pr.get("question_id")
    if qid and qid != pending.id:
        return {"resolved": False, "selected_option": None, "cleared": False, "stale": True}

    # First-class delegation
    if pr.get("resolution") == "delegated":
        slots = pr.get("delegated_slots") or [pending.slot]
        if pending.slot in slots or not pr.get("delegated_slots"):
            slots = list({*(pr.get("delegated_slots") or []), pending.slot})
            return {
                "resolved": True,
                "cleared": True,
                "selected_option": None,
                "resolution": "delegated",
                "delegated_slots": slots,
                "delegated_scope": pr.get("delegated_scope") or pending.scope or "session",
            }

    resolved = bool(pr.get("resolved"))
    selected = pr.get("selected_option")
    qtype = pending.type
    msg = (user_message or "").strip()

    if qtype == "choice":
        if msg and (_BARE_YES_RE.match(msg) or _BARE_NO_RE.match(msg)):
            return {
                "resolved": False,
                "selected_option": None,
                "cleared": False,
                "bare_affirmation_blocked": True,
            }
        if resolved:
            if selected is None:
                resolved = False
            else:
                match = _match_option(str(selected), pending.options)
                if match is None:
                    resolved = False
                    selected = None
                elif msg and not _option_evidenced_in_message(match, msg, pending.options):
                    resolved = False
                    selected = None
                else:
                    selected = match
        return {
            "resolved": resolved,
            "selected_option": selected,
            "cleared": resolved,
            "resolution": "answered" if resolved else None,
        }

    if qtype == "yes_no":
        if msg and _BARE_YES_RE.match(msg):
            return {
                "resolved": True,
                "selected_option": "yes",
                "cleared": True,
                "resolution": "answered",
            }
        if msg and _BARE_NO_RE.match(msg):
            return {
                "resolved": True,
                "selected_option": "no",
                "cleared": True,
                "resolution": "answered",
            }
        return {
            "resolved": resolved,
            "selected_option": selected,
            "cleared": resolved,
            "resolution": "answered" if resolved else None,
        }

    if qtype in {"open", "numeric", "clarify"}:
        # Do not clear open/clarify on resolved flag alone — needs fresh slot evidence
        # (reconcile_pending_with_fresh_evidence). Keep LLM hint for logging.
        return {
            "resolved": False,
            "selected_option": selected,
            "cleared": False,
            "llm_claims_resolved": resolved,
            "resolution": None,
        }

    return {"resolved": False, "selected_option": None, "cleared": False}


def _match_option(selected: str, options: list[str]) -> Optional[str]:
    s = selected.strip().lower()
    for opt in options:
        if opt.strip().lower() == s:
            return opt
    # substring soft match only when unique
    hits = [opt for opt in options if s in opt.strip().lower() or opt.strip().lower() in s]
    if len(hits) == 1:
        return hits[0]
    return None


def _option_evidenced_in_message(
    selected: str,
    message: str,
    options: list[str],
) -> bool:
    """Require the shopper's utterance to evidence the chosen option (type rule)."""
    msg = message.strip().lower()
    if not msg:
        return False
    # Direct / unique soft match of the whole message to an option
    hit = _match_option(msg, options)
    if hit is not None and hit.strip().lower() == selected.strip().lower():
        return True
    # Selected label (or a token of it) appears in the message
    sel = selected.strip().lower()
    if sel and sel in msg:
        return True
    tokens = [t for t in re.split(r"[^a-z0-9\u0980-\u09ff]+", sel) if len(t) >= 3]
    evidenced = [t for t in tokens if t in msg]
    if evidenced and all(t not in {"the", "and", "for", "top"} or t == "top" for t in evidenced):
        # "top" alone is too weak; require another token or exact phrase
        if evidenced == ["top"]:
            return "tank" in msg or "vest" in msg
        return True
    return False


def apply_resolution_to_state(
    session: SessionState,
    validation: dict[str, Any],
) -> None:
    pending = session.pending_question
    if not pending or not validation.get("cleared"):
        return
    selected = validation.get("selected_option")
    if validation.get("resolution") == "delegated":
        slots = validation.get("delegated_slots") or [pending.slot]
        for s in slots:
            if s and s not in session.delegated_slots:
                session.delegated_slots.append(str(s))
        session.delegated_scope = validation.get("delegated_scope") or pending.scope or "session"
        session.last_resolved_pending_key = session.pending_key()
        session.set_pending(None)
        return
    # Recovery offer yes/no is handled by accept/decline in converse — do not orphan
    if pending.slot == "pending_offer":
        if session.pending_offer and not session.pending_offer.consumed:
            # Resolution cleared without explicit accept path → treat as decline
            session.decline_offer("pending_cleared_without_accept")
        else:
            session.set_pending(None)
        return
    if pending.type == "choice" and selected is not None:
        session.apply_operations(
            [
                {
                    "slot": pending.slot,
                    "operation": "replace",
                    "value": selected,
                    "source": "explicit",
                    "status": "known",
                    "candidates": [],
                }
            ]
        )
        session.clear_delegation_for_slots([pending.slot])
    elif pending.type == "yes_no" and selected is not None:
        truthy = str(selected).lower() in {"yes", "true", "1", "y", "হ্যাঁ", "ha", "sure", "ok", "okay"}
        if pending.slot not in {"pending_offer"}:
            session.apply_operations(
                [
                    {
                        "slot": pending.slot,
                        "operation": "replace",
                        "value": truthy if pending.slot not in {"budget_max"} else session.scalar(pending.slot),
                        "source": "explicit",
                        "status": "known",
                    }
                ]
            )
    session.last_resolved_pending_key = f"{pending.slot}|{pending.type}|{pending.scope}|{pending.item_id or ''}"
    session.set_pending(None)


def _update_answers_pending(
    updates: list[dict[str, Any]],
    pending: PendingQuestion,
) -> bool:
    """True if this turn's accepted ops explicitly answer the pending slot."""
    slot = pending.slot
    for u in updates or []:
        if not isinstance(u, dict):
            continue
        op = str(u.get("operation") or "").lower()
        if op not in {"add", "replace"}:
            continue
        status = u.get("status") or "known"
        if status not in {"known", None} and status != "known":
            # ambiguous garment candidates are not a final answer
            if status == "ambiguous":
                continue
        if u.get("slot") == slot and u.get("value") is not None:
            if pending.scope == "item" and pending.item_id:
                if u.get("item_id") and str(u.get("item_id")) != pending.item_id:
                    continue
            return True
        if (
            slot == "color"
            and u.get("slot") == "outfit_item"
            and u.get("color") is not None
        ):
            if pending.item_id and str(u.get("item_id") or "") != pending.item_id:
                continue
            if pending.scope == "item" and not pending.item_id:
                continue
            return True
        if slot == "outfit_items" and u.get("slot") in {"outfit_items", "outfit_item"}:
            return True
    return False


def reconcile_pending_with_fresh_evidence(
    session: SessionState,
    validation: dict[str, Any],
    updates: list[dict[str, Any]],
    *,
    version_before: int,
) -> dict[str, Any]:
    """
    Resolve pending only with fresh evidence this turn — never because a slot
    was already known before the question was asked.
    """
    pending = session.pending_question
    if not pending:
        return validation

    if validation.get("cleared"):
        return validation

    # Fresh explicit update answering this pending (question must predate the update)
    created = int(pending.created_at_version or 0)
    if created <= version_before and _update_answers_pending(updates, pending):
        key = session.pending_key()
        session.clear_delegation_for_slots([pending.slot])
        session.last_resolved_pending_key = key
        session.set_pending(None)
        return {
            **validation,
            "resolved": True,
            "cleared": True,
            "resolution": "answered",
            "fresh_update": True,
        }

    return validation


def install_pending_from_model(
    session: SessionState,
    proposed_pending: Optional[dict[str, Any]],
    clarification_useful: bool,
    *,
    block_slots: Optional[list[str]] = None,
) -> None:
    """Set a new pending question from model proposal when useful and well-formed."""
    if not clarification_useful or not proposed_pending:
        return
    data = dict(proposed_pending)
    slot = str(data.get("slot") or "")
    if block_slots and slot in block_slots:
        return
    # Do not re-ask a slot we just resolved this turn
    resolved_key = session.last_resolved_pending_key
    if resolved_key and slot and resolved_key.startswith(f"{slot}|"):
        return
    if session.pending_question and not data.get("replace_existing"):
        if not data.get("id") or data.get("id") == session.pending_question.id:
            return
    if not data.get("id"):
        data["id"] = session.new_question_id()
    # Defaults for required_for_search — only garment/audience block search.
    # Style/color/occasion choices must stay optional (never force ask-over-search).
    if "required_for_search" not in data:
        data["required_for_search"] = slot in {"garment", "audience"}
    data["created_at_version"] = session.state_version
    q = PendingQuestion.from_dict(data)
    if q is None:
        return
    if q.type == "choice" and len(q.options) < 2:
        return
    session.set_pending(q)


def search_ready(session: SessionState) -> bool:
    if session.recommendation_mode in {
        "outfit",
        "multiple_independent_items",
    } and session.outfit_items:
        return True
    if session.get("garment").status == "known" or session.working_assumption:
        return True
    return False


def has_blocking_pending(session: SessionState, validation: Optional[dict[str, Any]] = None) -> bool:
    pending = session.pending_question
    if not pending:
        return False
    if validation and validation.get("resolved"):
        return False
    if pending.required_for_search:
        return True
    if pending.type == "choice" and pending.slot in {"garment", "audience"}:
        return True
    return False


def validate_turn_progress(
    session: SessionState,
    *,
    action: str,
    clarification_useful: bool,
    validation: dict[str, Any],
    pending_key_before: Optional[str],
    resolved_this_turn: bool,
) -> dict[str, Any]:
    """
    After decide_action: block redundant asks for a just-resolved question.
    Never force search past genuine blocking ambiguity.
    """
    out = {
        "action": action,
        "clarification_useful": clarification_useful,
        "corrected": False,
        "reason": None,
    }
    pending = session.pending_question
    pending_key = session.pending_key()

    # Redundant ask: we resolved this turn (or just cleared) but same slot was reinstalled
    if resolved_this_turn and pending and session.last_resolved_pending_key:
        resolved_slot = (session.last_resolved_pending_key or "").split("|", 1)[0]
        if pending.slot == resolved_slot:
            session.set_pending(None)
            out["clarification_useful"] = False
            out["corrected"] = True
            out["reason"] = "redundant_resolved_ask"
            pending = None
            pending_key = None

    # Asking again for the same unresolved key after answer/delegation evidence
    if (
        action == "ask"
        and resolved_this_turn
        and not has_blocking_pending(session, validation)
    ):
        out["clarification_useful"] = False
        if search_ready(session):
            out["action"] = "search"
            out["corrected"] = True
            out["reason"] = out["reason"] or "resolved_proceed_search"
        else:
            out["action"] = "chat" if action == "ask" else action
            out["corrected"] = True
            out["reason"] = out["reason"] or "resolved_no_force_search"

    # Same pending fingerprint with no resolution — stall hint only (no permanent ban)
    if (
        action == "ask"
        and pending_key
        and pending_key_before
        and pending_key == pending_key_before
        and not resolved_this_turn
        and not has_blocking_pending(session, validation)
        and search_ready(session)
        and not clarification_useful
    ):
        # Optional prefs still pending but not useful → search
        out["action"] = "search"
        out["corrected"] = True
        out["reason"] = "optional_pending_search_ready"

    return out


def build_visual_search_description(session: SessionState, model_visual: Optional[str]) -> str:
    if model_visual and str(model_visual).strip():
        # Prefer anchoring on requested_garment when exploratory search is active
        req = session.requested_garment
        if req and req.lower() not in str(model_visual).lower():
            return f"{req}; {str(model_visual).strip()}"
        return str(model_visual).strip()
    parts: list[str] = []
    audience = session.scalar("audience")
    if audience:
        parts.append(str(audience))
    color = session.scalar("color")
    if color:
        parts.append(str(color))
    # Authoritative shopper request over remapped garment slot
    req = session.requested_garment
    garment = session.scalar("garment")
    gslot = session.get("garment")
    if req:
        parts.append(str(req))
    elif gslot.status == "ambiguous" and session.working_assumption:
        parts.append(str(session.working_assumption))
    elif garment:
        parts.append(str(garment))
    elif gslot.candidates:
        parts.append(str(gslot.candidates[0]))
    style = session.scalar("style")
    if style:
        parts.append(str(style))
    occasion = session.scalar("occasion")
    if occasion:
        parts.append(f"for {occasion}")
    notes = session.scalar("visual_notes")
    if notes:
        parts.append(str(notes))
    assumption = session.working_assumption
    if assumption and assumption not in parts:
        parts.append(f"(assuming {assumption})")
    return " ".join(parts).strip() or "clothing"


def decide_action(
    proposed_action: str,
    session: SessionState,
    clarification_useful: bool,
    validation: dict[str, Any],
) -> str:
    """
    Soft ownership of action: prefer model proposal; only override for structural necessity.

    Clarification is usefulness-based (model flag), never a slot-count checklist.
    Missing color/style/occasion alone must not force ask.
    Optional (non-blocking) pending must not block search.
    Feasibility: do not ask optional color/style/budget when catalog availability is unverified.
    """
    action = (proposed_action or "chat").lower()
    if action not in {"ask", "search", "chat"}:
        action = "chat"

    pending = session.pending_question
    blocking = has_blocking_pending(session, validation)

    # Blocking unresolved choice / required_for_search → ask (unless search-under-assumption)
    if blocking:
        if action == "search" and session.working_assumption and pending and pending.type == "choice":
            return "search"
        return "ask"

    from backend.engine.catalog_availability import availability_blocks_optional_clarify

    _OPTIONAL = {"color", "style", "budget_max", "occasion", "brand"}
    if availability_blocks_optional_clarify(session):
        if action == "ask" and pending and pending.slot in _OPTIONAL:
            if search_ready(session):
                return "search"
            return "chat"
        clarification_useful = False

    # Non-blocking pending + useful clarify: allow ask, but do not force over search
    if pending and clarification_useful and action != "search":
        return "ask"

    # Model said clarification is NOT useful → do not force ask for empty optional slots
    if action == "ask" and not clarification_useful:
        if search_ready(session):
            return "search"
        return "chat"

    if action == "search" and search_ready(session) and not clarification_useful:
        return "search"

    return action


def compose_ask_message(
    session: SessionState,
    reply_draft: Optional[str],
) -> str:
    pending = session.pending_question
    draft = (reply_draft or "").strip()
    # If a choice is still open, prefer the pending prompt over a draft that
    # falsely claims a selection was made.
    if pending and pending.type == "choice" and pending.prompt:
        if draft and "?" in draft:
            return draft
        return pending.prompt
    if draft:
        return draft
    if pending and pending.prompt:
        return pending.prompt
    lang = session.scalar("language") or "en"
    if lang == "bn":
        return "আরেকটু বলুন—কী ধরনের পোশাক খুঁজছেন?"
    return "Could you tell me a bit more about what you're looking for?"


def validated_live_offer(session: SessionState):
    """
    Recovery/substitution authorization waiting for the shopper on the active goal.
    Non-null pending_offer alone is insufficient.
    """
    offer = session.pending_offer
    if offer is None or offer.consumed:
        return None
    if str(getattr(offer, "txn_status", "proposed") or "proposed") != "proposed":
        return None
    if not offer.proposed_change or not (offer.prompt and str(offer.prompt).strip()):
        return None
    goal = session.shopping_goal
    if offer.goal_id and goal and offer.goal_id != goal.goal_id:
        return None
    if goal is not None and offer.goal_id is None:
        # Legacy offer without binding — do not treat as validated recovery ask
        return None
    pref = int(getattr(goal, "preference_revision", 0) or 0) if goal else 0
    if int(getattr(offer, "goal_preference_revision", 0) or 0) != pref:
        return None
    return offer


def _partial_outfit_base(language: str) -> str:
    if language == "bn":
        return "কিছু জিনিস পেয়েছি, কিন্তু পুরো আউটফিট মিলাতে পারিনি।"
    return (
        "I found some suitable pieces, but couldn't assemble a complete coordinated outfit."
    )


def _independent_partial_message(session: SessionState, language: str) -> Optional[str]:
    """
    Honest per-item copy when some independent items fulfilled and others missed.
    Never uses coordinated-outfit failure wording unless a coordination group failed.
    """
    outcomes = list(session.last_per_item_outcomes or [])
    if not outcomes:
        return None
    fulfilled = [o for o in outcomes if o.get("status") == "fulfilled"]
    missed = [o for o in outcomes if o.get("status") != "fulfilled"]
    if not fulfilled or not missed:
        return None
    # Map item_id → garment label
    labels = {it.item_id: (it.garment or it.item_id) for it in session.outfit_items}
    ok_names = [str(labels.get(o["item_id"], o["item_id"])) for o in fulfilled]
    miss_names = [str(labels.get(o["item_id"], o["item_id"])) for o in missed]
    if language == "bn":
        return (
            f"{', '.join(ok_names)} পেয়েছি, "
            f"কিন্তু {', '.join(miss_names)} এর মিল পাইনি।"
        )
    return (
        f"I found matches for {', '.join(ok_names)}, "
        f"but couldn't find suitable options for {', '.join(miss_names)}."
    )


def _should_use_outfit_partial_wording(session: SessionState, outfits: list) -> bool:
    """Coordinated outfit failure copy only when combo judge actually ran and failed."""
    if not outfits or outfits[0].get("completeness") != "partial":
        return False
    if session.last_combination_judge_invoked:
        return True
    # Legacy pure-outfit path without multi-item flags
    return session.recommendation_mode == "outfit" and not session.last_per_item_outcomes


def finalize_recommend_response(
    session: SessionState,
    *,
    action: str,
    products: list[dict[str, Any]],
    outfits: list[dict[str, Any]],
    failure_stage: Optional[str],
    reply_draft: Optional[str],
) -> tuple[str, str, list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Single post-search decision: recovery asks only from validated_live_offer.
    Clarification pending_question is preserved separately when appropriate.
    """
    from backend.engine.catalog_availability import honest_availability_message

    language = str(session.scalar("language") or "en")
    offer = validated_live_offer(session)
    has_cards = bool(products) or bool(outfits)
    clarification = (
        session.pending_question
        if session.pending_question and session.pending_question.slot != "pending_offer"
        else None
    )
    indep_partial = _independent_partial_message(session, language)

    # Stale / unbound recovery offer must not drive the reply
    if (
        session.pending_offer
        and not session.pending_offer.consumed
        and offer is None
        and str(getattr(session.pending_offer, "txn_status", "")) == "proposed"
    ):
        session.invalidate_offer("stale_or_unbound_at_finalize")

    if offer is not None:
        msg = str(offer.prompt).strip()
        if has_cards:
            if indep_partial:
                base = indep_partial
            elif _should_use_outfit_partial_wording(session, outfits):
                base = _partial_outfit_base(language)
            elif products:
                base = compose_search_message(session, reply_draft, products)
            else:
                base = (reply_draft or "").strip() or (
                    "এইগুলো দেখেন তো।" if language == "bn" else "Take a look at these."
                )
            return "ask", f"{base} {msg}".strip(), products, outfits
        return "ask", msg, [], []

    if has_cards:
        # Showing results: drop leftover clarify pending so the next utterance isn't a
        # forced subtype search that often returns empty and breaks trust.
        if clarification is not None and clarification.slot != "pending_offer":
            session.set_pending(None)
            clarification = None
        if indep_partial:
            msg = indep_partial
        elif _should_use_outfit_partial_wording(session, outfits):
            msg = _partial_outfit_base(language)
        elif products:
            msg = compose_search_message(session, reply_draft, products)
        else:
            raw = (reply_draft or "").strip()
            msg = (
                raw
                if raw and not _draft_is_clarifying_ask(raw)
                else (
                    "এইগুলো দেখেন তো।" if language == "bn" else "Take a look at these."
                )
            )
        return "search", msg, products, outfits

    # No cards — unsuccessful path without inventing recovery
    if clarification is not None:
        return "ask", compose_ask_message(session, reply_draft), [], []

    if failure_stage in {"exception", "verification_failed"} or (
        (session.last_catalog_resolution or {}).get("status") == "verification_failed"
    ):
        return "chat", honest_availability_message(session, language=language), [], []

    if session.requested_garment or session.last_catalog_resolution:
        msg = honest_availability_message(session, language=language)
    else:
        msg = compose_search_message(session, None, [])
    return "chat", msg, [], []


def _draft_is_clarifying_ask(draft: str) -> bool:
    """True when draft asks the shopper to pick a subtype/pref instead of presenting results."""
    text = (draft or "").strip()
    if not text:
        return False
    low = text.lower()
    if "?" in text or "？" in text:
        return True
    hints = (
        "নাকি",
        "কোন ",
        "কী ",
        "কি ",
        "which ",
        "what type",
        "what kind",
        "formal or",
        "casual or",
        "slim naki",
        "slim or",
        "prefer",
    )
    return any(h in low or h in text for h in hints)


def compose_search_message(
    session: SessionState,
    reply_draft: Optional[str],
    products: list[dict[str, Any]],
) -> str:
    """Prefer the model's natural reply_draft; minimal fallback only if draft unusable."""
    draft = (reply_draft or "").strip()
    lang = session.scalar("language") or "en"
    if products:
        # Never pair product cards with a subcategory/preference interrogative
        if draft and not _draft_is_clarifying_ask(draft):
            return draft
        return "এইগুলো দেখেন তো।" if lang == "bn" else "Take a look at these."

    # Empty results: keep a natural miss draft, but drop false "here are products" claims
    if draft:
        low = draft.lower()
        false_show = any(
            c in low
            for c in (
                "here are",
                "here is",
                "i found",
                "i'll show",
                "showing you",
                "পেয়েছি",
                "দেখালাম",
            )
        )
        if not false_show:
            return draft
    assumption = session.working_assumption
    if lang == "bn":
        base = "এতে মিল পাইনি।"
        if assumption:
            base += f" ({assumption} ধরে খুঁজেছি।)"
        return base
    base = "I couldn't find a good match for that."
    if assumption:
        base += f" (Searched assuming {assumption}.)"
    return base


def compose_chat_message(reply_draft: Optional[str], language: str = "en") -> str:
    if reply_draft and reply_draft.strip():
        return reply_draft.strip()
    # Empty draft only — keep minimal so TTS/UI aren't stuck silent
    if language == "bn":
        return "আরেকটু বলুন তো।"
    return "Tell me a bit more."
