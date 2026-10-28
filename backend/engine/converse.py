from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

from backend import config
from backend.engine.dialog_policy import (
    apply_resolution_to_state,
    decide_action,
    install_pending_from_model,
    reconcile_pending_with_fresh_evidence,
    search_ready,
    sync_eligible_categories,
    validate_pending_resolution,
    validate_turn_progress,
)
from backend.engine.openai_client import chat_complete
from backend.engine.outfit_expand import apply_scoped_color_update, expand_outfit_from_single_item
from backend.engine.session import SessionState, SlotValue

logger = logging.getLogger(__name__)

_BN_RE = re.compile(r"[\u0980-\u09FF]")


def detect_language(text: str) -> str:
    return "bn" if _BN_RE.search(text) else "en"


UNDERSTAND_PROMPT = """You are the language-understanding component of Fitting Room, a Bangladesh fashion shopping assistant.
Shoppers use English, Bangla (Bangladesh), or Banglish. Interpret meaning with conversation context and the current shopping state.

You receive catalog_categories — exact supported product category labels ("T-Shirt" ≠ "Shirt" ≠ "Polo Shirt").

Catalog grounding (critical):
- Preserve the shopper's requested garment wording in the garment slot (and optional requested_garment field).
- Do NOT silently rename an unmapped term to a parent catalog label (e.g. do not replace the shopper's term with "Underwear" or "Pants").
- If products might live under broader catalog labels, emit broader_candidate_categories with those exact catalog labels for exploration only.
- Never claim catalog presence, "in stock", or category availability — the backend verifies matches.
- Prefer "matching products" language in reply_draft over inventory claims.

Recommendation modes (choose semantically, not from fixed phrases):
- single_item: one garment recommendation
- alternatives: other options for the same garment goal
- comparison: compare a few suitable options
- outfit: garments meant to be worn/judged together (emit coordination_groups spanning those items)
- multiple_independent_items: several garments that need NOT coordinate (e.g. underwear + sneakers); emit outfit_items without coordination_groups

For multi-item modes emit outfit_items with stable item_id values (item_1, item_2, …), each an independent
shopping goal (role, garment, optional style/color). Never collapse shirt+pants into one garment value.
Item-specific corrections target one item_id only ("make the pants darker" → outfit_item op on that id).
When some items must coordinate (shirt+trousers for dinner) and others need not (wallet), put only the
coordinating item_ids in coordination_groups; leave independent items ungrouped.

Corrections / deixis (critical):
- shopping_state.assistant_suggestions lists prior proposals with suggestion_id + label.
- When the shopper rejects "these/those" alternatives, emit correction.target_type=assistant_suggestion
  and correction.target_ids with the concrete suggestion_id values — never invent IDs.
- Also emit operations with operation=reject_suggestion and target_id for each rejected suggestion.
- Rejecting suggestions does NOT rewrite requested_garment / original request unless the shopper
  clearly asks for a different garment (emit a separate garment/outfit update in the same turn).
- If the referent is ambiguous and no suggestion_id fits, omit correction / leave target_ids empty —
  do not guess or mutate unrelated slots.

Semantic relationships (proposals only — backend verifies):
- proposed_relationships: [{catalog_label, relationship: equivalent|substitute|complement|related|unrelated, rationale}]
- Do NOT claim roles_compatible or inventory. Complements are add-item, never "instead of".

Return ONLY JSON with this shape:
{
  "requested_garment": "shopper's garment wording when distinct from catalog labels, else null",
  "broader_candidate_categories": ["CatalogLabelIfExploring"],
  "correction": {
    "target_type": "assistant_suggestion|shown_products|original_request|outfit_item|pending_offer|null",
    "target_ids": ["suggestion_…"],
    "issue": "short"
  },
  "proposed_relationships": [
    {"catalog_label": "CatalogLabel", "relationship": "equivalent|substitute|complement|related|unrelated", "rationale": "short"}
  ],
  "coordination_groups": [{"group_id": "cg_1", "item_ids": ["item_1", "item_2"]}],
  "updates": [
    {
      "slot": "audience|garment|color|occasion|style|budget_max|brand|visual_notes|language|eligible_categories|recommendation_mode|outfit_items|outfit_item|working_assumption|exclude_shown|excluded_ids|broader_candidate_categories|coordination_groups|reject_suggestion",
      "operation": "add|replace|remove|reject_suggestion",
      "value": "...",
      "target_id": "suggestion_…",
      "item_id": "item_1",
      "role": "top",
      "garment": "Shirt",
      "style": "casual",
      "color": null,
      "source": "explicit|inferred|assumption",
      "status": "known|ambiguous|unknown",
      "candidates": [],
      "eligible_categories": []
    }
  ],
  "pending_resolution": {
    "question_id": "id of current pending question or null",
    "resolved": false,
    "resolution": null,
    "selected_option": null,
    "delegated_slots": [],
    "delegated_scope": null,
    "reason": "short"
  },
  "preference_delegation": [],
  "clarification_useful": false,
  "proposed_pending": {
    "id": null,
    "type": "yes_no|choice|open|numeric|clarify",
    "slot": "garment|audience|color|pending_offer|...",
    "scope": "session|outfit|item",
    "item_id": null,
    "required_for_search": false,
    "prompt": "one useful spoken question matching the shopper's register (BD Bangla / Banglish / English)",
    "options": ["..."],
    "replace_existing": false
  },
  "proposed_action": "ask|search|chat",
  "visual_search_description": "English appearance description for single-item search, or null",
  "reply_draft": "short spoken companion line in the shopper's register — never canned; NOT proof products were found",
  "working_assumption": null,
  "recommendation_mode": "single_item|alternatives|comparison|outfit|multiple_independent_items",
  "goal_intent": "continue|refine|replace",
  "aesthetic_updates": {}
}

Spoken language / reply_draft (critical for Bangladesh voice):
- Match SCRIPT as well as language:
  • Bangla script input → colloquial BD Bangla script reply (Dhaka shop talk).
  • Latin Banglish (e.g. "black panjabi dao") → short Banglish in Latin script, not Bangla letters.
  • Clear English → English.
- BD spoken vibe when using Bangla script: short, warm, everyday — NOT West Bengal literary/shuddho
  Bengali, NOT stiff translated English.
- Good vibe examples (style only — do not copy blindly):
  Bangla: "কালো পাঞ্জাবি দেখাচ্ছি—কেমন লাগছে?", "এইগুলো দেখেন তো।", "এই কালারে মিল পাইনি—অন্য কালার চলবে?"
  Banglish: "Black panjabi dekhacchi — slim naki regular?"
- Avoid: overly formal phrasing, Indian Bengali idioms, long essays, calqued English shopping copy.
- Keep product/English fashion terms when natural (panjabi, genji, saree, T-shirt).
- reply_draft and proposed_pending.prompt must both follow this register. Max ~2 short spoken sentences.

Rules:
- Emit state CHANGES as operations. Do not dump a full state overwrite.
- goal_intent: continue=same shopping goal; refine=update prefs/requirements on same goal_id;
  replace=abandon current goal and start a new one. Occasion change alone is NOT replace unless
  the shopper clearly starts a different shopping project.
- Interpret Bengali/Banglish/English semantically into normalized slot values (e.g. color). No translation dictionary.
- When the shopper answers a pending question (any slot, any language), you MUST emit the answering
  update for that slot AND set pending_resolution (resolved or resolution=delegated).
- When the shopper asks you to suggest/choose a preference ("সাজেস্ট করো", "you decide"), set
  pending_resolution.resolution="delegated" with delegated_slots (e.g. ["color"]). Do NOT invent a hard
  color or budget_max number — the visual engine will choose.
- Later explicit preferences supersede prior delegation (emit the explicit update).
- For multi-garment coordinated looks use recommendation_mode=outfit + coordination_groups.
  For unrelated multi-buy (underwear and sneakers) use multiple_independent_items, outfit_items, empty coordination_groups.
  Emit replace outfit_items with the full item list (item_id, role, garment). Preserve prior context; do not restart.
- Color scope: if the shopper means one garment only, use outfit_item + item_id; if outfit-wide or delegated,
  do not force the same hard color on every item.
- To patch one item: slot=outfit_item with item_id and fields to change.
- budget_max for outfits is the TOTAL outfit budget, never per garment. Never invent budget ceilings.
- Local clothing terms (e.g. genji): keep ambiguous with catalog-oriented candidates; never invent foreign styles.
- clarification_useful: missing attributes are not automatic requirements. Shirt+pants+casual+menswear is enough to search.
  Optional color/style alone must not block search. required_for_search=true only for blocking garment/audience choices.
- Search vs clarify (critical for trust): NEVER do both in one turn.
  If proposed_action is "search", set clarification_useful=false, omit proposed_pending, and write reply_draft as a
  short presentational line only (e.g. showing options) — do NOT ask subtype/style/color/formal-vs-casual in that draft.
  Ask subtype only when proposed_action is "ask" and you are NOT searching yet.
- pending_resolution follows question TYPE. If pending_question.slot is pending_offer, bare yes/sure may resolve yes_no.
- When a pending_offer exists and the user gives a NEW shopping request (not yes/no), do not force-resolve the offer;
  emit updates for the new request (backend invalidates the offer).
- proposed_action is a proposal only. reply_draft must not claim product cards exist.
- Always write reply_draft as a short spoken companion line in the shopper's register
  (search success, miss, or clarify). Do not use fixed English catalog boilerplate.
- Language slot: bn for Bangla script / Bangla-dominant Banglish; else en.
"""


def _parse_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    return json.loads(text)


def understand_turn(
    session: SessionState,
    user_message: str,
    catalog_categories: Optional[list[str]] = None,
) -> dict[str, Any]:
    import time

    language_hint = detect_language(user_message)
    payload = {
        "shopping_state": session.snapshot(),
        "pending_question": session.pending_question.to_dict() if session.pending_question else None,
        "recent_history": session.history[-12:],
        "user_message": user_message,
        "language_hint": language_hint,
        "catalog_categories": catalog_categories or [],
    }
    t0 = time.perf_counter()
    response = chat_complete(
        messages=[
            {"role": "system", "content": UNDERSTAND_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        # Cap completion budget — understand JSON rarely needs the full judge budget
        max_tokens=min(1600, int(config.OPENAI_MAX_OUTPUT_TOKENS)),
        temperature=0.2,
    )
    understand_ms = int((time.perf_counter() - t0) * 1000)
    logger.info("understand_ms=%s", understand_ms)
    raw = response.choices[0].message.content or "{}"
    try:
        data = _parse_json(raw)
    except Exception as exc:
        logger.warning("Understand JSON parse failed: %s | %s", exc, raw[:400])
        data = {
            "updates": [
                {
                    "slot": "language",
                    "operation": "replace",
                    "value": language_hint,
                    "source": "inferred",
                }
            ],
            "pending_resolution": {
                "question_id": session.pending_question.id if session.pending_question else None,
                "resolved": False,
                "selected_option": None,
                "reason": "parse_error",
            },
            "clarification_useful": True,
            "proposed_pending": {
                "type": "open",
                "slot": "garment",
                "prompt": (
                    "কী ধরনের পোশাক খুঁজছেন বলুন তো?"
                    if language_hint == "bn"
                    else "What kind of clothing are you looking for?"
                ),
                "options": [],
            },
            "proposed_action": "ask",
            "visual_search_description": None,
            "reply_draft": None,
            "working_assumption": None,
        }
    if not isinstance(data, dict):
        data = {}
    return data


def converse_turn(
    session: SessionState,
    user_message: str,
    catalog_categories: Optional[list[str]] = None,
    category_index: Optional[dict[str, str]] = None,
    catalog=None,
) -> dict[str, Any]:
    """
    Understand → validate ops → apply → outfit expand → fresh-evidence resolve
    → decide → progress guard → commit integrity.
    """
    from backend.engine.recovery import accept_pending_offer
    from backend.engine.shopping_goal import sync_shopping_goal

    data = understand_turn(session, user_message, catalog_categories=catalog_categories)

    version_before = session.state_version
    mode_before = session.recommendation_mode
    shown_before = list(session.shown_ids)
    pending_before = session.pending_question
    pending_key_before = session.pending_key()
    session.last_resolved_pending_key = None
    session.offer_just_accepted = False

    updates = data.get("updates") or []
    if not isinstance(updates, list):
        updates = []

    # General pending pass: if pending open and understand emitted no answering evidence,
    # one reconsider focused on resolving the pending question (any slot/language — not color-only).
    data, updates = _maybe_general_pending_reconsider(
        session,
        user_message,
        data,
        updates,
        catalog_categories=catalog_categories,
    )

    mode = data.get("recommendation_mode")
    if mode and isinstance(mode, str):
        updates.append(
            {"slot": "recommendation_mode", "operation": "replace", "value": mode}
        )

    if not any(isinstance(u, dict) and u.get("slot") == "language" for u in updates):
        updates.append(
            {
                "slot": "language",
                "operation": "replace",
                "value": detect_language(user_message),
                "source": "inferred",
            }
        )

    wa = data.get("working_assumption")
    if wa:
        updates.append(
            {
                "slot": "working_assumption",
                "operation": "replace",
                "value": wa,
                "source": "assumption",
            }
        )

    # Scoped color rewrite before apply (item-targeted pending)
    updates = apply_scoped_color_update(session, updates, pending_before)

    # Phase 1: grounded corrections before garment remaps / apply
    from backend.engine.semantic_suggestions import (
        apply_corrections_and_rejects,
        normalize_relationship,
        register_suggestions,
    )

    updates, correction_trace = apply_corrections_and_rejects(session, data, updates)
    session.last_correction_trace = correction_trace

    rels_raw = data.get("proposed_relationships") or []
    session.last_semantic_relationships = []
    if isinstance(rels_raw, list):
        for r in rels_raw:
            if not isinstance(r, dict) or not r.get("catalog_label"):
                continue
            session.last_semantic_relationships.append(
                {
                    "catalog_label": str(r["catalog_label"]),
                    "relationship": normalize_relationship(r.get("relationship")),
                    "rationale": str(r.get("rationale") or "")[:240],
                    "verified": False,
                }
            )

    cg = data.get("coordination_groups")
    if isinstance(cg, list):
        updates.append(
            {"slot": "coordination_groups", "operation": "replace", "value": cg}
        )

    # Catalog grounding: preserve requested_garment; demote unauthorized parent remaps
    from backend.engine.catalog_availability import (
        demote_unauthorized_garment_remap,
        ensure_requested_garment,
        resolve_catalog_availability,
        availability_blocks_optional_clarify,
        honest_availability_message,
        strip_unverified_availability_claims,
    )
    from backend.engine.category_resolver import resolve_to_catalog_categories

    goal_intent = str(data.get("goal_intent") or "continue").lower()
    correction_only = bool(
        correction_trace.get("applied")
        and (correction_trace.get("correction") or {}).get("target_type")
        == "assistant_suggestion"
        and not any(
            isinstance(u, dict)
            and u.get("slot") in {"garment", "outfit_items", "outfit_item"}
            and u.get("operation") in {"add", "replace"}
            for u in updates
        )
    )
    substantive_garment = any(
        isinstance(u, dict)
        and u.get("slot") in {"garment", "outfit_items", "outfit_item", "recommendation_mode"}
        and u.get("operation") in {"add", "replace"}
        for u in updates
    )
    # Goal-first: resolve replace / new garment before consuming any pending offer
    force_req = (goal_intent == "replace" or substantive_garment) and not correction_only
    if data.get("requested_garment") and not correction_only:
        ensure_requested_garment(session, str(data["requested_garment"]), force=force_req)
    elif not correction_only:
        for u in updates:
            if not isinstance(u, dict) or u.get("slot") != "garment" or not u.get("value"):
                continue
            val = str(u["value"]).strip()
            resolved = resolve_to_catalog_categories(
                garment_value=val,
                candidates=None,
                catalog_index=category_index or {},
            )
            if not resolved:
                ensure_requested_garment(session, val, force=force_req)
                break
        else:
            for u in updates:
                if isinstance(u, dict) and u.get("slot") == "garment" and u.get("value"):
                    ensure_requested_garment(
                        session, str(u["value"]), force=force_req or not session.requested_garment
                    )
                    break

    # Goal-first: replace sync / invalidate stale offers before any accept
    if goal_intent == "replace":
        sync_shopping_goal(
            session,
            goal_intent="replace",
            aesthetic_updates=data.get("aesthetic_updates")
            if isinstance(data.get("aesthetic_updates"), dict)
            else None,
        )
    elif (
        substantive_garment
        and not correction_only
        and session.pending_offer
        and not session.pending_offer.consumed
    ):
        session.invalidate_offer("new_request")

    # Fresh garment ask: clear sticky catalog filters / alts from prior request
    if substantive_garment and not correction_only and force_req:
        session.assistant_suggestions = []
        session.pending_broader_candidates = []
        session.authorized_alternative = None
        session.search_interpretation = {}
        session.last_catalog_resolution = None
        # Drop stale eligible labels (e.g. prior Saree) so they cannot drive the new search
        session.slots["eligible_categories"] = SlotValue(
            value=[],
            source="inferred",
            status="unknown",
            candidates=[],
        )
        # New garment goal — do not keep prior product cards in "shown" memory
        session.shown_ids = []

    broader_from_model: list[str] = []
    raw_broader = data.get("broader_candidate_categories")
    if isinstance(raw_broader, list):
        broader_from_model.extend(str(c) for c in raw_broader if c)

    updates, demoted_broader = demote_unauthorized_garment_remap(
        session, updates, category_index or {}
    )
    for c in demoted_broader:
        if c not in broader_from_model:
            broader_from_model.append(c)
    if session.requested_garment and not any(
        isinstance(u, dict) and u.get("slot") == "garment" and u.get("operation") in {"add", "replace"}
        for u in updates
    ):
        g = session.get("garment")
        if g.status != "known" or str(g.value or "") != session.requested_garment:
            updates.append(
                {
                    "slot": "garment",
                    "operation": "replace",
                    "value": session.requested_garment,
                    "source": "explicit",
                    "status": "known",
                }
            )
    session.pending_broader_candidates = list(broader_from_model)
    if broader_from_model:
        register_suggestions(
            session,
            broader_from_model,
            source="availability",
            relationship="related",
        )

    validation = validate_pending_resolution(
        session,
        data.get("pending_resolution"),
        user_message=user_message,
        data=data,
    )

    # Transactional recovery: only after goal transition; explicit yes/no
    offer_accepted = False
    _YES = {"yes", "y", "sure", "ok", "okay", "haan", "ha", "হ্যাঁ", "true", "1"}
    _NO = {"no", "n", "nope", "nah", "না", "na", "false", "0"}
    if (
        session.pending_offer
        and not session.pending_offer.consumed
        and session.pending_question
        and session.pending_question.slot == "pending_offer"
        and session.pending_question.type == "yes_no"
        and validation.get("resolved")
        and validation.get("resolution") != "delegated"
    ):
        selected = validation.get("selected_option")
        sel_l = str(selected).strip().lower() if selected is not None else ""
        msg_l = user_message.strip().lower()
        is_yes = msg_l in _YES or sel_l in _YES
        is_no = msg_l in _NO or sel_l in _NO
        if is_yes and not is_no:
            if catalog is not None:
                result = accept_pending_offer(session, catalog)
                offer_accepted = bool(result.get("ok"))
                if not offer_accepted:
                    # Failed accept already invalidates; clear question
                    session.pending_question = None
            validation = {
                **validation,
                "cleared": True,
                "offer_accepted": offer_accepted,
            }
            updates = [
                u
                for u in updates
                if isinstance(u, dict) and u.get("slot") in {"language"}
            ]
        elif is_no:
            session.decline_offer("shopper_declined")
            validation = {**validation, "cleared": True, "offer_declined": True}
            updates = [
                u
                for u in updates
                if isinstance(u, dict) and u.get("slot") in {"language"}
            ]

    elif session.pending_offer and not session.pending_offer.consumed:
        substantive = any(
            isinstance(u, dict)
            and u.get("slot")
            in {
                "garment",
                "outfit_items",
                "outfit_item",
                "color",
                "style",
                "budget_max",
                "recommendation_mode",
            }
            for u in updates
        )
        # Invalidate on substantive new request even if model marked pending resolved
        if substantive:
            session.invalidate_offer("new_request")

    if (
        session.pending_question
        and session.pending_question.type == "choice"
        and not validation.get("resolved")
    ):
        options_l = {o.strip().lower() for o in session.pending_question.options}
        slot = session.pending_question.slot
        kept: list[Any] = []
        for u in updates:
            if not isinstance(u, dict):
                kept.append(u)
                continue
            status = u.get("status") or "known"
            if (
                u.get("slot") == slot
                and u.get("operation") in {"add", "replace"}
                and status == "known"
                and u.get("value") is not None
                and str(u.get("value")).strip().lower() in options_l
            ):
                logger.info("Blocked premature %s resolve via updates: %s", slot, u.get("value"))
                continue
            kept.append(u)
        updates = kept

    # Never invent hard budget under delegation
    if validation.get("resolution") == "delegated":
        updates = [
            u
            for u in updates
            if not (
                isinstance(u, dict)
                and u.get("slot") == "budget_max"
                and u.get("operation") in {"add", "replace"}
                and "budget_max" in (validation.get("delegated_slots") or [])
            )
        ]
        # Strip hard color when color is delegated — visual engine chooses
        if "color" in (validation.get("delegated_slots") or []):
            updates = [
                u
                for u in updates
                if not (
                    isinstance(u, dict)
                    and u.get("slot") == "color"
                    and u.get("operation") in {"add", "replace"}
                )
            ]

    rejected = session.apply_operations(updates)
    if rejected:
        logger.info("Rejected state ops: %s", rejected)

    # Outfit expand (anchors) before pending reconcile
    expand_outfit_from_single_item(
        session,
        mode_before=mode_before,
        shown_ids_before=shown_before,
        updates=updates,
    )

    if not offer_accepted:
        apply_resolution_to_state(session, validation)

    validation = reconcile_pending_with_fresh_evidence(
        session,
        validation,
        updates,
        version_before=version_before,
    )
    # If reconcile cleared via fresh update but apply_resolution already ran
    if validation.get("cleared") and session.pending_question:
        session.last_resolved_pending_key = session.pending_key()
        session.clear_delegation_for_slots([session.pending_question.slot])
        session.set_pending(None)

    resolved_this_turn = bool(validation.get("cleared") or validation.get("resolution"))

    clarification_useful = bool(data.get("clarification_useful"))
    if validation.get("bare_affirmation_blocked"):
        clarification_useful = True
    if validation.get("resolution") == "delegated":
        clarification_useful = False

    # Cheap catalog availability before optional clarification / action
    if catalog is not None and session.requested_garment:
        resolve_catalog_availability(
            session,
            catalog,
            broader_candidates=session.pending_broader_candidates,
            run_visual_probe=False,
        )

    block_slots = list(validation.get("delegated_slots") or [])
    if resolved_this_turn and pending_before:
        block_slots.append(pending_before.slot)
    # Feasibility gate: block optional color/style/budget asks when unverified
    _OPTIONAL_ASK_SLOTS = {"color", "style", "budget_max", "occasion", "brand"}
    if availability_blocks_optional_clarify(session):
        block_slots.extend(_OPTIONAL_ASK_SLOTS)
        clarification_useful = False
        proposed_pend = data.get("proposed_pending")
        if isinstance(proposed_pend, dict) and proposed_pend.get("slot") in _OPTIONAL_ASK_SLOTS:
            data = {**data, "proposed_pending": None}
        if session.pending_question and session.pending_question.slot in _OPTIONAL_ASK_SLOTS:
            session.set_pending(None)

    # Model wants to search this turn → do not stack a subtype/style pending alongside it
    _proposed_act = str(data.get("proposed_action") or "").lower()
    if _proposed_act == "search":
        clarification_useful = False
        pend = data.get("proposed_pending")
        if isinstance(pend, dict):
            pslot = str(pend.get("slot") or "")
            g_known = session.get("garment").status == "known" or bool(session.working_assumption)
            if pslot in _OPTIONAL_ASK_SLOTS or (pslot == "garment" and g_known):
                data = {**data, "proposed_pending": None}

    if not (session.pending_offer and not session.pending_offer.consumed):
        install_pending_from_model(
            session,
            data.get("proposed_pending"),
            clarification_useful,
            block_slots=block_slots,
        )

    if validation.get("cleared"):
        clarification_useful = bool(data.get("clarification_useful")) and session.pending_question is not None
        if validation.get("resolution") == "delegated":
            clarification_useful = False
        if availability_blocks_optional_clarify(session):
            clarification_useful = False

    proposed_action = str(data.get("proposed_action") or "chat")
    if offer_accepted:
        proposed_action = "search"
        clarification_useful = False
    if validation.get("resolution") == "delegated" and proposed_action == "ask":
        proposed_action = "search"

    action = decide_action(proposed_action, session, clarification_useful, validation)
    if offer_accepted:
        action = "search"

    # Availability-driven action: explore/verify, offer alternative, or honest miss
    res = session.last_catalog_resolution or {}
    status = res.get("status")
    if status == "possible_match" and search_ready(session):
        action = "search"
        clarification_useful = False
    elif status in {"no_verified_match", "verification_failed", "alternative_only"}:
        if (
            action == "ask"
            and session.pending_question
            and session.pending_question.slot in _OPTIONAL_ASK_SLOTS
        ):
            action = "chat"
        if status == "alternative_only" and not (
            session.pending_offer and not session.pending_offer.consumed
        ):
            action = "chat"
        if status in {"no_verified_match", "verification_failed"} and not res.get(
            "can_claim_available"
        ):
            action = "chat"

    # Same-turn trust: if we are searching, drop optional subtype/style/color asks
    # so we never show cards and also demand a subcategory in one breath.
    if action == "search":
        clarification_useful = False
        pq = session.pending_question
        if pq and pq.slot != "pending_offer":
            g_known = session.get("garment").status == "known" or bool(session.working_assumption)
            if pq.slot in _OPTIONAL_ASK_SLOTS or (pq.slot == "garment" and g_known):
                session.set_pending(None)

    progress = validate_turn_progress(
        session,
        action=action,
        clarification_useful=clarification_useful,
        validation=validation,
        pending_key_before=pending_key_before,
        resolved_this_turn=resolved_this_turn,
    )
    action = progress["action"]
    clarification_useful = progress["clarification_useful"]

    aesthetic = data.get("aesthetic_updates")
    if not isinstance(aesthetic, dict):
        aesthetic = None
    # Avoid double-replace if goal already minted earlier this turn
    late_intent = str(data.get("goal_intent") or "continue")
    if goal_intent == "replace" and session.shopping_goal is not None:
        late_intent = "continue"
    sync_shopping_goal(
        session,
        goal_intent=late_intent,
        aesthetic_updates=aesthetic,
    )

    session.commit_integrity()
    sync_eligible_categories(session, category_index or {})

    # Re-apply search_interpretation after eligible sync
    if catalog is not None and session.requested_garment and session.last_catalog_resolution:
        from backend.engine.catalog_availability import _apply_search_interpretation

        _apply_search_interpretation(session, session.last_catalog_resolution)

    visual = data.get("visual_search_description")
    if visual is not None:
        visual = str(visual).strip() or None

    reply_draft = data.get("reply_draft")
    can_claim = bool((session.last_catalog_resolution or {}).get("can_claim_available"))
    reply_draft = strip_unverified_availability_claims(str(reply_draft or ""), can_claim) or reply_draft
    # Prefer the model's natural wording; static availability copy only if draft empty
    if (
        action == "chat"
        and status
        in {
            "no_verified_match",
            "verification_failed",
            "alternative_only",
            "possible_match",
        }
        and not (reply_draft or "").strip()
    ):
        lang = session.scalar("language") or "en"
        reply_draft = honest_availability_message(session, language=str(lang))

    substantive_updates = any(
        isinstance(u, dict)
        and u.get("slot")
        in {
            "garment",
            "outfit_items",
            "outfit_item",
            "color",
            "style",
            "budget_max",
            "recommendation_mode",
            "audience",
        }
        and u.get("operation") in {"add", "replace", "remove"}
        for u in updates
    )

    return {
        "action": action,
        "reply_draft": reply_draft,
        "visual_search_description": visual,
        "clarification_useful": clarification_useful,
        "pending_resolution": validation,
        "model_proposed_action": proposed_action,
        "rejected_ops": rejected,
        "offer_accepted": offer_accepted,
        "progress": progress,
        "goal_intent": data.get("goal_intent") or "continue",
        "catalog_resolution": session.last_catalog_resolution,
        "substantive_updates": substantive_updates,
        "correction_trace": session.last_correction_trace,
        "semantic_relationships": list(session.last_semantic_relationships),
    }


def _update_answers_pending_slot(updates: list, pending) -> bool:
    if not pending:
        return False
    slot = pending.slot
    for u in updates or []:
        if not isinstance(u, dict):
            continue
        if u.get("operation") not in {"add", "replace"}:
            continue
        if u.get("slot") == slot and u.get("value") is not None:
            return True
        if slot == "color" and u.get("slot") == "outfit_item" and u.get("color") is not None:
            return True
    return False


def _maybe_general_pending_reconsider(
    session: SessionState,
    user_message: str,
    data: dict[str, Any],
    updates: list,
    *,
    catalog_categories: Optional[list[str]] = None,
) -> tuple[dict[str, Any], list]:
    """
    One general pending-resolution pass when the primary understand turn left
    an open pending unanswered. Applies to any slot/language — not color-specific.
    """
    pending = session.pending_question
    if not pending or pending.slot == "pending_offer":
        return data, updates
    pr = data.get("pending_resolution") if isinstance(data.get("pending_resolution"), dict) else {}
    if pr.get("resolution") == "delegated" or pr.get("resolved"):
        return data, updates
    if _update_answers_pending_slot(updates, pending):
        return data, updates
    # Skip choice when bare yes already blocked path will handle
    if pending.type == "choice" and len(user_message.strip()) < 2:
        return data, updates

    payload = {
        "shopping_state": session.snapshot(),
        "pending_question": pending.to_dict(),
        "user_message": user_message,
        "catalog_categories": catalog_categories or [],
        "instruction": (
            "The shopper may be answering the pending_question. "
            "Return the SAME JSON schema as usual. If their message answers that question "
            "in any language, emit the answering update and pending_resolution. "
            "If they delegate, use resolution=delegated. "
            "If unrelated, keep resolved=false and do not invent values."
        ),
    }
    try:
        response = chat_complete(
            messages=[
                {"role": "system", "content": UNDERSTAND_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            max_tokens=700,
            temperature=0.1,
        )
        raw = response.choices[0].message.content or "{}"
        retry = _parse_json(raw)
    except Exception as exc:
        logger.warning("general pending reconsider failed: %s", exc)
        return data, updates

    if not isinstance(retry, dict):
        return data, updates
    retry_updates = retry.get("updates") or []
    if not isinstance(retry_updates, list):
        retry_updates = []
    # Merge: prefer retry answering ops + pending_resolution
    merged = list(updates)
    for u in retry_updates:
        if isinstance(u, dict) and u.get("slot"):
            merged.append(u)
    if retry.get("pending_resolution"):
        data = {**data, "pending_resolution": retry["pending_resolution"]}
    if retry.get("preference_delegation"):
        data = {**data, "preference_delegation": retry["preference_delegation"]}
    if retry.get("proposed_action"):
        data = {**data, "proposed_action": retry["proposed_action"]}
    data = {**data, "pending_reconsider_used": True}
    return data, merged


def reconsider_action(
    session: SessionState,
    user_message: str,
    previous: dict[str, Any],
    retrieval_signal: dict[str, Any],
    catalog_categories: Optional[list[str]] = None,
    category_index: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """One optional reconsider when proposed search is unsupported."""
    payload = {
        "shopping_state": session.snapshot(),
        "user_message": user_message,
        "previous_decision": {
            "action": previous.get("action"),
            "visual_search_description": previous.get("visual_search_description"),
            "reply_draft": previous.get("reply_draft"),
        },
        "retrieval_signal": retrieval_signal,
        "catalog_categories": catalog_categories or [],
        "instruction": (
            "Your previous proposed search appears unsupported. "
            "Return JSON {proposed_action, reply_draft, visual_search_description, "
            "clarification_useful, proposed_pending, working_assumption, updates}. "
            "Prefer ask with one useful question, or chat with an honest miss. "
            "Do not invent products. Missing optional attributes are not automatic asks. "
            "reply_draft / prompts: spoken Bangladeshi Bangla or Banglish when language is bn — "
            "colloquial Dhaka-shop style, not literary Indian Bengali."
        ),
    }
    response = chat_complete(
        messages=[
            {"role": "system", "content": UNDERSTAND_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        max_tokens=700,
        temperature=0.2,
    )
    raw = response.choices[0].message.content or "{}"
    try:
        data = _parse_json(raw)
    except Exception:
        return previous

    updates = data.get("updates") or []
    if isinstance(updates, list) and updates:
        session.apply_operations(updates)
    if data.get("working_assumption"):
        session.working_assumption = str(data["working_assumption"])
    clarification_useful = bool(data.get("clarification_useful"))
    install_pending_from_model(session, data.get("proposed_pending"), clarification_useful)
    session.commit_integrity()
    sync_eligible_categories(session, category_index or {})
    action = decide_action(
        str(data.get("proposed_action") or "ask"),
        session,
        clarification_useful,
        {"resolved": session.pending_question is None},
    )
    visual = data.get("visual_search_description")
    return {
        "action": action,
        "reply_draft": data.get("reply_draft") or previous.get("reply_draft"),
        "visual_search_description": (
            str(visual).strip() if visual else previous.get("visual_search_description")
        ),
        "clarification_useful": clarification_useful,
        "pending_resolution": previous.get("pending_resolution"),
        "model_proposed_action": data.get("proposed_action"),
        "rejected_ops": [],
        "reconsidered": True,
    }
